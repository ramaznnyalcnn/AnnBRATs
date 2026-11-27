"""Aşama 2 değerlendirmesi. Alt komutlar (sırayla):

  dogrulama    Üç model, doğrulamanın her çekiminde 15 açık alt kümenin hepsinde, TTA'lı WT/TC/ET Dice'ı (0,5 eşiği,
               iç içe bölgeler). Ayrıca eşik ızgarasındaki her τ için bölge başına Dice ve ET voksel sayısı.
               --kaynak F-A/F-B tek modelin μ/σ'sıyla tekrarlar (ortalama–tek model farkı için).
  esik         Her model için doğrulamada, hasta ağırlıklı ortalamayla: τ_WT, τ_TC ve birlikte (τ_ET, T).
               T: tahmin edilen ET bu kadar vokselden azsa ET silinir. 0,5 eşiğindeki T de (T_05) kaydedilir.
  karsilastir  Modeller arası eşleştirilmiş önyükleme (hasta düzeyinde), son işlem sonrası Dice ile. p değerleri
               her (grup, ölçü) içindeki üç karşılaştırma için Holm ile düzeltilir; birincil sonuç "hepsi/ort".
  karistir     μ karıştırma testi: gizli sekansların μ/σ'sı başka bir hastanınkiyle değiştirilince Dice ne kadar düşer.
  ablasyon     Aynı görünümlerde üç koşul: özgün; kâhin (gizli μ = gerçek bölgesel ortalama, σ = 0); σ = 0.
  doz          Görünüm başına Aşama 1 hatası |μ̄ − gerçek| ile Dice kazancının (B-mu − B, B-mu-sigma − B)
               sıra korelasyonu, aynı gizleme içinde; güven aralığı hasta önyüklemesiyle. Yalnız CPU.
  test         Kilitli test (bir kez): 15 alt küme, TTA, doğrulamada seçilmiş (τ, T); Dice 128³'te ve özgün
               240×240×155 ızgarada, HD95 özgün ızgarada. Yalnız yerelde (test hacimleri ve özgün etiketler zip'te).

Çıktılar <egitim-dizini>/degerlendirme altına yazılır.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import asama2_veri as V
from asama2_model import UNet3B
from asama2_paket import asama1_ortami

MODELLER = ("B", "B-mu", "B-mu-sigma")
KARSILASTIRMALAR = (("B-mu", "B"), ("B-mu-sigma", "B"), ("B-mu-sigma", "B-mu"))
ESIK_IZGARASI = (0, 10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000)  # 128³ vokseli; 1 voksel ≈ 1,9 mm kenar, 6,84 mm³
TAU_IZGARASI = (0.3, 0.4, 0.5, 0.6, 0.7)  # bölge başına olasılık eşiği
BOLGELER = ("wt", "tc", "et")
HD_BOS = 373.13  # BraTS kuralı: tahmin ya da gerçekten yalnız biri boşsa HD95 (mm)
ONYUKLEME = 10_000


def tau_adi(t):
    return f"p{round(t * 100)}"


def model_yukle(dizin, paket, cihaz):
    k = torch.load(Path(dizin) / "en_iyi.pt", map_location="cpu", weights_only=True)
    if k["ust"]["paket"] != paket.ozet:
        raise ValueError(f"{dizin}: model başka bir paketle eğitilmiş ({k['ust']['paket']} ≠ {paket.ozet}).")
    a = k["ust"]["ayar"]
    model = UNet3B(V.KANAL[k["ust"]["model"]], a["taban"], a["seviye"], artik=a["artik"])
    model.load_state_dict(k["model"])
    model.to(cihaz).eval()
    model.tur, model.epoch = k["ust"]["model"], k["epoch"]
    return model


def yerli_izgara(o, cihaz):
    """Özgün ızgaradaki her voksel için 128³ küpteki normalize koordinat (grid_sample, align_corners=False).

    Önbellek, özgün hacmi [bas, bas+kenar) küpüne kırpıp kenar³ → 128³ trilineer örnekler. Tersinde özgün indis i
    küpte u = (i − bas + 0,5)·128/kenar − 0,5 konumuna, normalize koordinatta n = 2(i − bas + 0,5)/kenar − 1'e düşer.
    """
    g = o["geometri"]
    eksen = [(2 * (torch.arange(n, dtype=torch.float32) + 0.5 - b) / g["kenar"] - 1) for n, b in zip(g["sekil"], g["bas"])]
    d, h, w = torch.meshgrid(*eksen, indexing="ij")
    return torch.stack((w, h, d), -1)[None].to(cihaz)  # grid_sample son eksen sırası (W, H, D)


def yerli_gercek(o, cekim, cihaz):
    """Özgün ızgarada gerçek bölgeler ve voksel aralığı (mm, dizi eksenleri sırasıyla, afinin sütun normları)."""
    seg, afin = o["yerli"](cekim, "seg")
    aralik = torch.tensor(np.linalg.norm(np.asarray(afin)[:3, :3], axis=0), dtype=torch.float32, device=cihaz)
    return V.bolgeler(torch.from_numpy(np.rint(seg).astype(np.uint8)).to(cihaz))[None] > 0.5, aralik


def yuzey(m):
    """İkili hacmin yüzeyi: 6 komşusundan en az biri dışarıda olan vokseller."""
    p = F.pad(m[None, None].float(), (1, 1, 1, 1, 1, 1))[0, 0] > 0
    ic = (p[2:, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, :-2, 1:-1]
          & p[1:-1, 1:-1, 2:] & p[1:-1, 1:-1, :-2])
    return m & ~ic


def uzaklik_karesi(hedef, aralik, eleman=1 << 25):
    """Kesin Öklid uzaklık dönüşümü (karesi, mm²): her vokselin en yakın hedef vokseline uzaklığı.
    Ayrıştırılabilir: D_k(i) = min_j D_{k−1}(j) + ((i − j)·a_k)², eksenler sırayla (a_k eksen k'nin voksel aralığı).
    Her eksende satır başına n² işlem; bellek `eleman` sayıyla sınırlı parçalarla."""
    d = torch.where(hedef, 0.0, float("inf"))
    for eksen in range(3):
        x = d.movedim(eksen, -1)
        sekil, n = x.shape, x.shape[-1]
        x = x.reshape(-1, n)
        i = torch.arange(n, device=d.device, dtype=torch.float32)
        kare = ((i[:, None] - i[None, :]) * aralik[eksen]) ** 2
        parca = max(1, eleman // (n * n))
        x = torch.cat([(x[s:s + parca, None, :] + kare).amin(-1) for s in range(0, len(x), parca)])
        d = x.reshape(sekil).movedim(-1, eksen)
    return d


def hd95(tahmin, gercek, aralik):
    """HD95 = iki yöndeki yüzey uzaklıklarının birleşiminin 95. yüzdeliği:
    d(x, Y) = min_{y ∈ ∂Y} ‖x − y‖, HD95 = P95({d(x, G) : x ∈ ∂T} ∪ {d(y, T) : y ∈ ∂G}), T tahmin, G gerçek.
    İkisi de boşsa 0, yalnız biri boşsa HD_BOS. Hesap T ∪ G'nin sınır kutusunda yapılır; bütün yüzey noktaları
    kutunun içinde olduğundan sonuç kesindir."""
    bos_t, bos_g = not tahmin.any(), not gercek.any()
    if bos_t and bos_g:
        return 0.0
    if bos_t or bos_g:
        return HD_BOS
    st, sg = yuzey(tahmin), yuzey(gercek)
    nokta = torch.nonzero(st | sg)
    alt, ust = nokta.min(0).values.tolist(), (nokta.max(0).values + 1).tolist()
    kutu = tuple(slice(a, u) for a, u in zip(alt, ust))
    st, sg = st[kutu], sg[kutu]
    d1 = uzaklik_karesi(sg, aralik)[st]
    d2 = uzaklik_karesi(st, aralik)[sg]
    return float(torch.quantile(torch.cat((d1, d2)).sqrt(), 0.95))


def satirlar_yaz(yol, satirlar):
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".tmp")
    with gecici.open("w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, list(satirlar[0]))
        yaz.writeheader()
        yaz.writerows(satirlar)
    gecici.replace(yol)


def satirlar_oku(yol):
    with Path(yol).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------ ölçüm
@torch.no_grad()
def vakalari_olc(o, modeller, veri, istekler, cihaz, tta, isci, yerli=False, izgara=False, tau=None, hd=False):
    """Her istek (çekim, görünüm) için her modelin Dice'ı.

    tau: model → (τ_WT, τ_TC, τ_ET); verilmezse 0,5. izgara=True: TAU_IZGARASI'ndaki her τ için bölge başına,
    iç içe olmayan (p_k > τ) Dice ve ET voksel sayısı da yazılır (eşik seçimi için). yerli=True: özgün ızgarada Dice,
    hd=True ile özgün ızgarada HD95.
    """
    tau = tau or {}
    yerli_koord = yerli_izgara(o, cihaz) if yerli else None
    onceki, yerli_g, aralik = None, None, None
    satirlar, tavan = [], []
    yukleyici = DataLoader(veri, batch_size=1, sampler=istekler, num_workers=isci, pin_memory=cihaz.type == "cuda",
                           multiprocessing_context=V.ISCI_BAGLAMI if isci else None)
    for n, yigin in enumerate(yukleyici, 1):
        c, gizli = yigin["cekim"][0], tuple(s for s in yigin["gizli"][0].split("+") if s)
        if yerli and c != onceki:
            yerli_g, aralik = yerli_gercek(o, c, cihaz)
            # Çözünürlük tavanı: gerçek etiketin 128³ halini özgün ızgaraya geri örnekleyince ulaşılan Dice.
            h128 = V.bolgeler(yigin["seg"].to(cihaz)).float()
            geri = F.grid_sample(h128, yerli_koord, mode="bilinear", padding_mode="zeros", align_corners=False)
            tv = V.dice_skoru(V.ayrik(geri), yerli_g)[0].tolist()
            tavan.append(dict(cekim=c, hasta=o["hasta"][c], wt=tv[0], tc=tv[1], et=tv[2]))
            onceki = c
        for model in modeller:
            t = tuple(tau.get(model.tur, (0.5, 0.5, 0.5)))
            x, hedef = V.girdi_kur(yigin, model.tur, cihaz)
            p = V.tta_tahmin(model, x, tta)
            gercek = hedef > 0.5
            tahmin = V.ayrik(p, t)
            d = V.dice_skoru(tahmin, gercek)[0].tolist()
            satir = dict(model=model.tur, cekim=c, hasta=o["hasta"][c], acik=V.bit_maskesi(V.tumleyen(gizli)),
                         gizli_sayisi=len(gizli), kaynak=veri.kaynak, kip=veri.kip, tau="/".join(map(str, t)),
                         wt=d[0], tc=d[1], et=d[2],
                         n_et_tahmin=int(tahmin[:, 2].sum()), n_et_gercek=int(gercek[:, 2].sum()))
            if tau:  # eşik ayarının etkisi raporlansın diye 0,5 eşiğindeki Dice de
                d05 = V.dice_skoru(V.ayrik(p), gercek)[0].tolist()
                satir.update({f"e05_{k}": v for k, v in zip(BOLGELER, d05)})
            if izgara:
                for ti in TAU_IZGARASI:
                    ham = p > ti
                    dh = V.dice_skoru(ham, gercek)[0].tolist()
                    satir.update({f"{tau_adi(ti)}_{k}": v for k, v in zip(BOLGELER, dh)})
                    satir[f"{tau_adi(ti)}_n_et"] = int(ham[:, 2].sum())
            if yerli:
                q = F.grid_sample(p, yerli_koord, mode="bilinear", padding_mode="zeros", align_corners=False)
                yt = V.ayrik(q, t)
                yd = V.dice_skoru(yt, yerli_g)[0].tolist()
                satir.update(y_wt=yd[0], y_tc=yd[1], y_et=yd[2], y_n_et_gercek=int(yerli_g[:, 2].sum()))
                if hd:
                    satir.update({f"y_hd_{k}": hd95(yt[0, i], yerli_g[0, i], aralik) for i, k in enumerate(BOLGELER)})
            satirlar.append(satir)
        if n % 50 == 0 or n == len(istekler):
            print(f"{n}/{len(istekler)} görünüm", flush=True)
    return satirlar, tavan


def et_esikli(satir, T, onek="", et="et", n_et="n_et_tahmin"):
    """Tahmin edilen ET (128³ vokseli) T'den azsa ET silinir; Dice o durumda gerçek ET boşsa 1, değilse 0."""
    if int(satir[n_et]) >= T:
        return float(satir[onek + et])
    return 1.0 if int(satir[onek + "n_et_gercek"]) == 0 else 0.0


def hd_et_esikli(satir, T):
    """Aynı son işlemle özgün ızgarada ET HD95: ET silinince gerçek ET boşsa 0, değilse HD_BOS."""
    if int(satir["n_et_tahmin"]) >= T:
        return float(satir["y_hd_et"])
    return 0.0 if int(satir["y_n_et_gercek"]) == 0 else HD_BOS


def hasta_ortalamasi(satirlar, deger):
    """Önce hasta içinde (ziyaret × görünüm), sonra hastalar eşit ağırlıkla."""
    kisi = defaultdict(list)
    for s in satirlar:
        kisi[s["hasta"]].append(deger(s))
    return {h: float(np.mean(v)) for h, v in kisi.items()}


def genel_ortalama(satirlar, deger):
    return float(np.mean(list(hasta_ortalamasi(satirlar, deger).values())))


def holm(p):
    """Holm düzeltmesi: sıralı p_(1) ≤ … ≤ p_(m) için p̃_(i) = max_{j ≤ i} min(1, (m − j + 1)·p_(j))."""
    sira = np.argsort(p)
    m, en_buyuk, sonuc = len(p), 0.0, [0.0] * len(p)
    for j, i in enumerate(sira):
        en_buyuk = max(en_buyuk, min(1.0, (m - j) * p[i]))
        sonuc[i] = en_buyuk
    return sonuc


def sira_degeri(x):
    """Ortalama sıra (eşit değerler aynı sırayı paylaşır), 0'dan başlar."""
    _, ters, sayi = np.unique(x, return_inverse=True, return_counts=True)
    bas = np.cumsum(sayi) - sayi
    return (bas + (sayi - 1) / 2)[ters]


def spearman(x, y):
    rx, ry = sira_degeri(np.asarray(x)), sira_degeri(np.asarray(y))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------------------------------------------ komutlar
def ortam_ac(args, son_degerlendirme=False):
    if son_degerlendirme:
        os.environ["ASAMA1_SON_DEGERLENDIRME"] = "1"  # test etiketlerinin kilidi yalnız burada açılır
    o = asama1_ortami(args.cikti / "asama1-ortami", args.cihaz, korumali=False)
    cihaz = torch.device("cuda" if args.cihaz == "cuda" and torch.cuda.is_available() else "cpu")
    paket = V.Paket(args.paket)
    modeller = [model_yukle(args.egitim_dizini / m, paket, cihaz) for m in args.modeller]
    print("Modeller:", ", ".join(f"{m.tur} (epoch {m.epoch})" for m in modeller), flush=True)
    return o, cihaz, paket, modeller


def komut_dogrulama(args):
    o, cihaz, paket, modeller = ortam_ac(args)
    cekimler = paket.cekimler("dogrulama")[: 2 if args.deneme else None]
    istekler = [(c, V.tumleyen(acik), False) for c in cekimler for acik in V.ACIK_KUMELER]
    satirlar, _ = vakalari_olc(o, modeller, V.Asama2Veri(o, paket, kaynak=args.kaynak), istekler, cihaz, args.tta,
                               args.isci, izgara=True)
    yol = args.cikti / f"dogrulama-{args.kaynak}.csv"
    satirlar_yaz(yol, satirlar)
    print("Yazıldı:", yol)


def komut_esik(args):
    """τ_WT ve τ_TC ayrı ayrı, (τ_ET, T) birlikte seçilir; her biri doğrulamada hasta ağırlıklı Dice'ı en yüksek yapan.
    Eşitlikte 0,5'e en yakın τ ve en küçük T. Izgara Dice'ı iç içe değildir (p_k > τ); testte seçilen τ iç içe uygulanır."""
    satirlar = satirlar_oku(args.cikti / "dogrulama-ortalama.csv")
    izgara = f"{tau_adi(0.5)}_wt" in satirlar[0]
    sonuc = {}
    for m in sorted({s["model"] for s in satirlar}):
        alt = [s for s in satirlar if s["model"] == m]
        tablo_05 = {T: genel_ortalama(alt, lambda s: et_esikli(s, T)) for T in ESIK_IZGARASI}
        T_05 = max(ESIK_IZGARASI, key=lambda T: (round(tablo_05[T], 6), -T))
        kayit = dict(T_05=T_05, et_once=tablo_05[0], et_sonra_05=tablo_05[T_05], tablo_05=tablo_05,
                     tau=[0.5, 0.5, 0.5], T=T_05)
        if izgara:
            tau, bolge_tablo = [], {}
            for k in ("wt", "tc"):
                tb = {ti: genel_ortalama(alt, lambda s: float(s[f"{tau_adi(ti)}_{k}"])) for ti in TAU_IZGARASI}
                tau.append(max(TAU_IZGARASI, key=lambda ti: (round(tb[ti], 6), -abs(ti - 0.5))))
                bolge_tablo[k] = tb
            tb = {(ti, T): genel_ortalama(alt, lambda s: et_esikli(s, T, et=f"{tau_adi(ti)}_et",
                                                                   n_et=f"{tau_adi(ti)}_n_et"))
                  for ti in TAU_IZGARASI for T in ESIK_IZGARASI}
            ti_et, T = max(tb, key=lambda a: (round(tb[a], 6), -abs(a[0] - 0.5), -a[1]))
            tau.append(ti_et)
            bolge_tablo["et"] = {f"{a[0]}/{a[1]}": v for a, v in tb.items()}
            kayit.update(tau=tau, T=T, izgara=bolge_tablo,
                         secilen={k: (bolge_tablo[k][tau[i]] if k != "et" else tb[(ti_et, T)])
                                  for i, k in enumerate(BOLGELER)},
                         ham_05={k: bolge_tablo[k][0.5] for k in ("wt", "tc")} | {"et": tb[(0.5, 0)]})
            print(f"{m}: τ = {tau}, T = {T} · " + " ".join(
                f"{k.upper()} {kayit['ham_05'][k]:.4f} → {kayit['secilen'][k]:.4f}" for k in BOLGELER)
                + f" · (yalnız T, τ = 0,5: T_05 = {T_05}, ET {tablo_05[0]:.4f} → {tablo_05[T_05]:.4f})")
        else:
            print(f"{m}: T = {T_05} voksel · ET {tablo_05[0]:.4f} → {tablo_05[T_05]:.4f} (ızgara sütunları yok)")
        sonuc[m] = kayit
    (args.cikti / "esik.json").write_text(json.dumps(sonuc, indent=1), encoding="utf-8")


def onyukleme(fark, rng):
    """Hasta farklarının ortalaması için %95 güven aralığı ve iki yönlü önyükleme p değeri."""
    fark = np.asarray(fark)
    ornek = fark[rng.integers(0, len(fark), (ONYUKLEME, len(fark)))].mean(1)
    p = 2 * min((ornek <= 0).mean(), (ornek >= 0).mean())
    return float(fark.mean()), float(np.percentile(ornek, 2.5)), float(np.percentile(ornek, 97.5)), float(min(p, 1.0))


def karsilastir(satirlar, esikler, onek=""):
    """esikler: model → T (satırlardaki Dice hangi τ ile ölçüldüyse o τ'ya ait T). HD95 sütunları varsa (yalnız
    özgün ızgara, onek="y_") HD95 farkı da; HD95'te negatif fark iyidir."""
    def olcu(ad, T):
        if ad == "et":
            return lambda s: et_esikli(s, T, onek)
        if ad == "ort":
            return lambda s: (float(s[onek + "wt"]) + float(s[onek + "tc"]) + et_esikli(s, T, onek)) / 3
        if ad == "hd_et":
            return lambda s: hd_et_esikli(s, T)
        return lambda s: float(s[onek + ad])

    olculer = ["ort", "wt", "tc", "et"]
    if onek == "y_" and "y_hd_wt" in satirlar[0]:
        olculer += ["hd_wt", "hd_tc", "hd_et"]
    gruplar = {"hepsi": lambda s: True}
    gruplar.update({f"gizli={k}": (lambda k: lambda s: int(s["gizli_sayisi"]) == k)(k) for k in range(4)})
    gruplar.update({f"acik={V.bit_maskesi(a)}": (lambda b: lambda s: s["acik"] == b)(V.bit_maskesi(a)) for a in V.ACIK_KUMELER})
    rng = np.random.default_rng(0)
    cikti = []
    for grup, sec in gruplar.items():
        alt = [s for s in satirlar if sec(s)]
        for ad in olculer:
            v = {m: hasta_ortalamasi([s for s in alt if s["model"] == m], olcu(ad, esikler.get(m, 0)))
                 for m in MODELLER}
            aile = []
            for m1, m2 in KARSILASTIRMALAR:
                ortak = sorted(set(v[m1]) & set(v[m2]))
                if not ortak:
                    continue
                fark, alt95, ust95, p = onyukleme([v[m1][h] - v[m2][h] for h in ortak], rng)
                aile.append(dict(grup=grup, olcu=onek + ad, model1=m1, model2=m2,
                                 ort1=np.mean([v[m1][h] for h in ortak]), ort2=np.mean([v[m2][h] for h in ortak]),
                                 fark=fark, alt95=alt95, ust95=ust95, p=p, hasta=len(ortak)))
            for r, ph in zip(aile, holm([r["p"] for r in aile]) if aile else []):
                r.update(p_holm=ph, birincil=grup == "hepsi" and ad == "ort")
            cikti += aile
    return cikti


def yazdir_karsilastirma(cikti):
    for r in cikti:
        if r["grup"] in ("hepsi", "gizli=1", "gizli=2", "gizli=3") and r["olcu"].endswith("ort"):
            print(f"{r['grup']:9} {r['olcu']:5} {r['model1']:>10} − {r['model2']:<10} {r['fark']:+.4f} "
                  f"[{r['alt95']:+.4f}, {r['ust95']:+.4f}] p={r['p']:.4f} Holm {r['p_holm']:.4f} (n={r['hasta']})"
                  + (" · birincil" if r["birincil"] else ""))


def esikleri_oku(yol, anahtar):
    return {m: v.get(anahtar, v["T"]) for m, v in json.loads(Path(yol).read_text()).items()}


def komut_karsilastir(args):
    test = args.bolum == "test"
    # Doğrulama satırları 0,5 eşiğiyle ölçüldüğü için onun T'si (T_05); test satırları seçilmiş τ ile, onun T'si.
    esikler = esikleri_oku(args.cikti / "esik.json", "T" if test else "T_05")
    satirlar = satirlar_oku(args.cikti / ("test/test.csv" if test else "dogrulama-ortalama.csv"))
    cikti = karsilastir(satirlar, esikler)
    if test:
        cikti += karsilastir(satirlar, esikler, onek="y_")
    yol = args.cikti / ("test/karsilastirma.csv" if test else "karsilastirma-dogrulama.csv")
    satirlar_yaz(yol, cikti)
    yazdir_karsilastirma(cikti)
    print("Yazıldı:", yol)


def karsilik_gorunum(c):
    """Karıştırma testi için çekim başına sabit, en az bir sekansı gizli görünüm."""
    t = 0
    while not (g := V.gizleme_sec(c, 0, 1000 + t)):
        t += 1
    return g


def eslesmis_fark(m, a, b, k, rng):
    """a ve b aynı (çekim, görünüm) sırasında; hasta düzeyinde b − a farkının ortalaması ve güven aralığı."""
    def deger(s):
        return (float(s["wt"]) + float(s["tc"]) + float(s["et"])) / 3 if k == "ort" else float(s[k])
    kisi = defaultdict(list)
    for x, y in zip(a, b):
        assert (x["model"], x["cekim"], x["acik"]) == (y["model"], y["cekim"], y["acik"])
        kisi[x["hasta"]].append(deger(y) - deger(x))
    return onyukleme([np.mean(v) for v in kisi.values()], rng)


def komut_karistir(args):
    """Gizli sekansların μ/σ'sı başka bir hastanın aynı görünümdeki tahminiyle değiştirilir. Açık sekanslar,
    görüntüler ve μ'nün açık kanalları kendi hastasınındır. Geçerlilik maskesi de μ ile birlikte gelir. TTA 1
    (iki koşul aynı düzende ölçülür)."""
    args.modeller = [m for m in args.modeller if m != "B"]
    o, cihaz, paket, modeller = ortam_ac(args)
    cekimler = paket.cekimler("dogrulama")[: 4 if args.deneme else None]
    kisiler = sorted({o["hasta"][c] for c in cekimler})
    random.Random(0).shuffle(kisiler)
    ilk = {}
    for c in cekimler:
        ilk.setdefault(o["hasta"][c], c)
    eslesme = {k: ilk[kisiler[(i + 1) % len(kisiler)]] for i, k in enumerate(kisiler)}  # kimse kendisiyle eşleşmez

    veri = V.Asama2Veri(o, paket)
    sonuc = {}
    for ad, istekler in (("ozgun", [(c, karsilik_gorunum(c), False) for c in cekimler]),
                         ("karisik", [(c, karsilik_gorunum(c), False, eslesme[o["hasta"][c]]) for c in cekimler])):
        sonuc[ad], _ = vakalari_olc(o, modeller, veri, istekler, cihaz, 1, args.isci)
    satirlar = []
    for a, b in zip(sonuc["ozgun"], sonuc["karisik"]):
        satirlar.append(dict(model=a["model"], cekim=a["cekim"], hasta=a["hasta"], acik=a["acik"],
                             **{f"ozgun_{k}": a[k] for k in BOLGELER},
                             **{f"karisik_{k}": b[k] for k in BOLGELER}))
    satirlar_yaz(args.cikti / "karistirma.csv", satirlar)
    rng = np.random.default_rng(0)
    for m in args.modeller:
        a = [s for s in sonuc["ozgun"] if s["model"] == m]
        b = [s for s in sonuc["karisik"] if s["model"] == m]
        for k in BOLGELER:
            fark, a95, u95, p = eslesmis_fark(m, b, a, k, rng)
            print(f"{m:11} {k}: özgün − karışık = {fark:+.4f} [{a95:+.4f}, {u95:+.4f}] p={p:.4f}")


def komut_ablasyon(args):
    """En az bir sekansı gizli 14 görünümün hepsinde, TTA 1:
      kahin − ozgun   Aşama 1 kusursuz olsaydı kazanılacak Dice (üst sınır; model kusursuz μ'yü eğitimde görmedi)
      sigma0 − ozgun  σ'nın katkısı (yalnız B-mu-sigma; düşüş yoksa model σ'yı kullanmıyor)"""
    args.modeller = [m for m in args.modeller if m != "B"]
    o, cihaz, paket, modeller = ortam_ac(args)
    cekimler = paket.cekimler("dogrulama")[: 2 if args.deneme else None]
    istekler = [(c, V.tumleyen(acik), False) for c in cekimler for acik in V.ACIK_KUMELER if len(acik) < 4]
    sonuc = {}
    for kip in V.KIPLER:
        secili = [m for m in modeller if kip != "sigma0" or m.tur == "B-mu-sigma"]
        if secili:
            sonuc[kip], _ = vakalari_olc(o, secili, V.Asama2Veri(o, paket, kip=kip), istekler, cihaz, 1, args.isci)
    satirlar_yaz(args.cikti / "ablasyon.csv", [s for v in sonuc.values() for s in v])
    rng = np.random.default_rng(0)
    ozet = []
    for m in [m.tur for m in modeller]:
        a = [s for s in sonuc["normal"] if s["model"] == m]
        for kip in ("kahin", "sigma0"):
            b = [s for s in sonuc.get(kip, []) if s["model"] == m]
            if not b:
                continue
            for k in ("ort", *BOLGELER):
                fark, a95, u95, p = eslesmis_fark(m, a, b, k, rng)
                ozet.append(dict(model=m, kosul=kip, olcu=k, fark=fark, alt95=a95, ust95=u95, p=p))
                print(f"{m:11} {kip:6} − özgün {k:3}: {fark:+.4f} [{a95:+.4f}, {u95:+.4f}] p={p:.4f}")
    satirlar_yaz(args.cikti / "ablasyon-ozet.csv", ozet)


def komut_doz(args):
    """e = ort_{gizli s, geçerli hücre} |μ̄_s − μ_s|: görünümün Aşama 1 hatası (μ̄ değerlendirmede kullanılan karışım,
    μ gerçek bölgesel ortalama). Kazanç Δ = Dice_ort(model) − Dice_ort(B), 0,5 eşiğinde. ρ: aynı gizleme içinde
    çekimler arası Spearman korelasyonu; 14 gizlemenin ortalaması. Beklenen: ρ < 0 (hata büyüdükçe kazanç küçülür)."""
    satirlar = [s for s in satirlar_oku(args.cikti / "dogrulama-ortalama.csv") if int(s["gizli_sayisi"]) > 0]
    paket = V.Paket(args.paket)
    hata = {}
    for c in sorted({s["cekim"] for s in satirlar}):
        k = paket.oku(c)
        for acik in V.ACIK_KUMELER:
            gizli = V.tumleyen(acik)
            if not gizli:
                continue
            mu, _, gec = V.birlesik_tahmin(k, gizli, satirlar[0]["kaynak"])
            e = []
            for j, s in enumerate(gizli):
                i = V.SEKANSLAR.index(s)
                m = gec & k["acik_gecerli"][i]
                if m.any():
                    e.append(float((mu[j][m] - k["acik_ortalama"][i].float()[m]).abs().mean()))
            hata[(c, V.bit_maskesi(acik))] = float(np.mean(e)) if e else float("nan")

    def ort(s):
        return (float(s["wt"]) + float(s["tc"]) + float(s["et"])) / 3

    dice = {(s["model"], s["cekim"], s["acik"]): ort(s) for s in satirlar}
    hasta = {s["cekim"]: s["hasta"] for s in satirlar}
    gorunumler = sorted({s["acik"] for s in satirlar})
    rng = np.random.default_rng(0)
    cikti, ozet = [], []
    for m in ("B-mu", "B-mu-sigma"):
        kayit = [dict(model=m, cekim=c, hasta=hasta[c], acik=a, hata=hata[(c, a)], kazanc=dice[(m, c, a)] - dice[("B", c, a)])
                 for (c, a) in hata if (m, c, a) in dice and ("B", c, a) in dice and not np.isnan(hata[(c, a)])]
        if not kayit:
            continue
        cikti += kayit
        kisiler = sorted({r["hasta"] for r in kayit})
        kisi_gorunum = defaultdict(lambda: defaultdict(list))
        for r in kayit:
            kisi_gorunum[r["hasta"]][r["acik"]].append((r["hata"], r["kazanc"]))

        def rho(ornek_kisiler):
            degerler = []
            for a in gorunumler:
                g = [d for h in ornek_kisiler for d in kisi_gorunum[h][a]]
                if len(g) >= 3:
                    degerler.append(spearman([d[0] for d in g], [d[1] for d in g]))
            degerler = [d for d in degerler if not np.isnan(d)]
            return float(np.mean(degerler)) if degerler else float("nan")

        r0 = rho(kisiler)
        ornekler = [rho(rng.choice(kisiler, len(kisiler))) for _ in range(2000)]
        ornekler = [x for x in ornekler if not np.isnan(x)]
        a95, u95 = (np.percentile(ornekler, 2.5), np.percentile(ornekler, 97.5)) if ornekler else (np.nan, np.nan)
        # Hata çeyreklerine göre ortalama kazanç (bütün görünümler birlikte).
        sinir = np.quantile([r["hata"] for r in kayit], [0.25, 0.5, 0.75])
        ceyrek = [float(np.mean([r["kazanc"] for r in kayit if np.searchsorted(sinir, r["hata"]) == q])) for q in range(4)]
        ozet.append(dict(model=m, rho=r0, alt95=float(a95), ust95=float(u95), gorunum=len(kayit),
                         ceyrek_kazanc=ceyrek, ceyrek_sinir=sinir.tolist()))
        print(f"{m:11} ρ(hata, kazanç) = {r0:+.3f} [{a95:+.3f}, {u95:+.3f}] · hata çeyreklerinde kazanç "
              + " ".join(f"{v:+.4f}" for v in ceyrek))
    if cikti:
        satirlar_yaz(args.cikti / "doz.csv", cikti)
    (args.cikti / "doz-ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")


def komut_test(args):
    hedef = args.cikti / ("test-deneme" if args.deneme else "test")
    if hedef.exists() and not args.deneme:
        raise SystemExit(f"Kilitli test zaten yapılmış: {hedef}. Test bölmesi bir kez kullanılır.")
    esik_yolu = args.cikti / "esik.json"
    if not esik_yolu.is_file():
        raise SystemExit("Önce doğrulamada eşikler seçilmeli (esik komutu).")
    secim = json.loads(esik_yolu.read_text())
    eksik = [m for m in args.modeller if m not in secim]
    if eksik:
        raise SystemExit(f"esik.json'da eşiği olmayan model: {eksik}")
    tau = {m: v.get("tau", [0.5, 0.5, 0.5]) for m, v in secim.items()}
    esikler = {m: v["T"] for m, v in secim.items()}
    # Deneme, etiket kilidini açmadan doğrulama çekimleriyle yalnız kod yolunu sınar.
    o, cihaz, paket, modeller = ortam_ac(args, son_degerlendirme=not args.deneme)
    cekimler = paket.cekimler("dogrulama")[:2] if args.deneme else paket.cekimler("test")
    istekler = [(c, V.tumleyen(acik), False) for c in cekimler for acik in V.ACIK_KUMELER]
    satirlar, tavan = vakalari_olc(o, modeller, V.Asama2Veri(o, paket), istekler, cihaz, args.tta, args.isci,
                                   yerli=True, tau=tau, hd=True)
    hedef.mkdir(parents=True, exist_ok=True)
    satirlar_yaz(hedef / "test.csv", satirlar)
    satirlar_yaz(hedef / "cozunurluk-tavani.csv", tavan)
    cikti = karsilastir(satirlar, esikler) + karsilastir(satirlar, esikler, onek="y_")
    satirlar_yaz(hedef / "karsilastirma.csv", cikti)
    yazdir_karsilastirma(cikti)
    for m in args.modeller:
        alt = [s for s in satirlar if s["model"] == m]
        T = esikler[m]
        for onek, ad in (("", "128³"), ("y_", "özgün")):
            ort = {k: genel_ortalama(alt, (lambda k: lambda s: et_esikli(s, T, onek) if k == "et"
                                           else float(s[onek + k]))(k)) for k in BOLGELER}
            print(f"{m:11} {ad:6} WT {ort['wt']:.4f} TC {ort['tc']:.4f} ET {ort['et']:.4f}")
        hd = {k: genel_ortalama(alt, (lambda k: lambda s: hd_et_esikli(s, T) if k == "et"
                                      else float(s[f"y_hd_{k}"]))(k)) for k in BOLGELER}
        e05 = {k: genel_ortalama(alt, (lambda k: lambda s: float(s[f"e05_{k}"]))(k)) for k in BOLGELER}
        print(f"{m:11} HD95 mm WT {hd['wt']:.2f} TC {hd['tc']:.2f} ET {hd['et']:.2f} · τ = {tau[m]}, T = {T} · "
              f"0,5 eşiğinde (son işlemsiz) WT {e05['wt']:.4f} TC {e05['tc']:.4f} ET {e05['et']:.4f}")
    print("Çözünürlük tavanı (özgün ızgara):",
          " ".join(f"{k.upper()} {np.mean([float(t[k]) for t in tavan]):.4f}" for k in BOLGELER))
    print("Yazıldı:", hedef)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("komut", choices=("dogrulama", "esik", "karsilastir", "karistir", "ablasyon", "doz", "test"))
    p.add_argument("--egitim-dizini", type=Path, default=Path(__file__).resolve().parent / "sonuclar" / "asama2")
    p.add_argument("--paket", type=Path, default=Path(__file__).resolve().parent / "sonuclar" / "asama2-paket")
    p.add_argument("--cikti", type=Path, default=None, help="Varsayılan <egitim-dizini>/degerlendirme")
    p.add_argument("--modeller", nargs="+", default=list(MODELLER), choices=MODELLER)
    p.add_argument("--kaynak", default="ortalama", choices=("ortalama", "F-A", "F-B"))
    p.add_argument("--bolum", default="dogrulama", choices=("dogrulama", "test"), help="karsilastir için")
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--isci", type=int, default=3)
    p.add_argument("--cihaz", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deneme", action="store_true")
    args = p.parse_args()
    args.egitim_dizini, args.paket = args.egitim_dizini.resolve(), args.paket.resolve()
    args.cikti = (args.cikti or args.egitim_dizini / "degerlendirme").resolve()
    args.cikti.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    dict(dogrulama=komut_dogrulama, esik=komut_esik, karsilastir=komut_karsilastir, karistir=komut_karistir,
         ablasyon=komut_ablasyon, doz=komut_doz, test=komut_test)[args.komut](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
