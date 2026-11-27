"""Aşama 2 değerlendirmesi. Alt komutlar (sırayla):

  dogrulama    Üç model, doğrulamanın her çekiminde 15 açık alt kümenin hepsinde, TTA'lı WT/TC/ET Dice'ı.
               --kaynak F-A/F-B tek modelin μ/σ'sıyla tekrarlar (ortalama–tek model farkı için).
  esik         ET son işlem eşiği T: her model için doğrulamada hasta ağırlıklı ET Dice'ını en yüksek yapan T.
  karsilastir  Modeller arası eşleştirilmiş önyükleme (hasta düzeyinde), son işlem sonrası Dice ile.
  karistir     μ karıştırma testi: gizli sekansların μ/σ'sı başka bir hastanınkiyle değiştirilince Dice ne kadar düşer.
  test         Kilitli test (bir kez): 15 alt küme, TTA, doğrulamada seçilmiş T; Dice 128³'te ve özgün
               240×240×155 ızgarada. Yalnız yerelde (test hacimleri ve özgün etiketler zip'te).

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
ONYUKLEME = 10_000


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
    seg, _ = o["yerli"](cekim, "seg")
    return V.bolgeler(torch.from_numpy(np.rint(seg).astype(np.uint8)).to(cihaz))[None] > 0.5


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
def vakalari_olc(o, modeller, veri, istekler, cihaz, tta, isci, yerli=False):
    """Her istek (çekim, görünüm) için her modelin Dice'ı. yerli=True ise özgün ızgarada da."""
    izgara = yerli_izgara(o, cihaz) if yerli else None
    onceki, yerli_g = None, None
    satirlar, tavan = [], []
    yukleyici = DataLoader(veri, batch_size=1, sampler=istekler, num_workers=isci, pin_memory=cihaz.type == "cuda",
                           multiprocessing_context=V.ISCI_BAGLAMI if isci else None)
    for n, yigin in enumerate(yukleyici, 1):
        c, gizli = yigin["cekim"][0], tuple(s for s in yigin["gizli"][0].split("+") if s)
        if yerli and c != onceki:
            yerli_g = yerli_gercek(o, c, cihaz)
            # Çözünürlük tavanı: gerçek etiketin 128³ halini özgün ızgaraya geri örnekleyince ulaşılan Dice.
            h128 = V.bolgeler(yigin["seg"].to(cihaz)).float()
            geri = F.grid_sample(h128, izgara, mode="bilinear", padding_mode="zeros", align_corners=False)
            tv = V.dice_skoru(V.ayrik(geri), yerli_g)[0].tolist()
            tavan.append(dict(cekim=c, hasta=o["hasta"][c], wt=tv[0], tc=tv[1], et=tv[2]))
            onceki = c
        for model in modeller:
            x, hedef = V.girdi_kur(yigin, model.tur, cihaz)
            p = V.tta_tahmin(model, x, tta)
            tahmin, gercek = V.ayrik(p), hedef > 0.5
            d = V.dice_skoru(tahmin, gercek)[0].tolist()
            satir = dict(model=model.tur, cekim=c, hasta=o["hasta"][c], acik=V.bit_maskesi(V.tumleyen(gizli)),
                         gizli_sayisi=len(gizli), kaynak=veri.kaynak, wt=d[0], tc=d[1], et=d[2],
                         n_et_tahmin=int(tahmin[:, 2].sum()), n_et_gercek=int(gercek[:, 2].sum()))
            if yerli:
                q = F.grid_sample(p, izgara, mode="bilinear", padding_mode="zeros", align_corners=False)
                yt = V.ayrik(q)
                yd = V.dice_skoru(yt, yerli_g)[0].tolist()
                satir.update(y_wt=yd[0], y_tc=yd[1], y_et=yd[2], y_n_et_gercek=int(yerli_g[:, 2].sum()))
            satirlar.append(satir)
        if n % 50 == 0 or n == len(istekler):
            print(f"{n}/{len(istekler)} görünüm", flush=True)
    return satirlar, tavan


def et_esikli(satir, T, onek=""):
    """Tahmin edilen ET (128³ vokseli) T'den azsa ET silinir; Dice o durumda gerçek ET boşsa 1, değilse 0."""
    if int(satir["n_et_tahmin"]) >= T:
        return float(satir[onek + "et"])
    return 1.0 if int(satir[onek + "n_et_gercek"]) == 0 else 0.0


def hasta_ortalamasi(satirlar, deger):
    """Önce hasta içinde (ziyaret × görünüm), sonra hastalar eşit ağırlıkla."""
    kisi = defaultdict(list)
    for s in satirlar:
        kisi[s["hasta"]].append(deger(s))
    return {h: float(np.mean(v)) for h, v in kisi.items()}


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
    satirlar, _ = vakalari_olc(o, modeller, V.Asama2Veri(o, paket, kaynak=args.kaynak), istekler, cihaz, args.tta, args.isci)
    yol = args.cikti / f"dogrulama-{args.kaynak}.csv"
    satirlar_yaz(yol, satirlar)
    print("Yazıldı:", yol)


def komut_esik(args):
    satirlar = satirlar_oku(args.cikti / "dogrulama-ortalama.csv")
    sonuc = {}
    for m in sorted({s["model"] for s in satirlar}):
        alt = [s for s in satirlar if s["model"] == m]
        tablo = {T: float(np.mean(list(hasta_ortalamasi(alt, lambda s: et_esikli(s, T)).values()))) for T in ESIK_IZGARASI}
        en_iyi = max(ESIK_IZGARASI, key=lambda T: (round(tablo[T], 6), -T))  # eşitlikte küçük T
        sonuc[m] = dict(T=en_iyi, et_once=tablo[0], et_sonra=tablo[en_iyi], tablo=tablo)
        print(f"{m}: T = {en_iyi} voksel · ET {tablo[0]:.4f} → {tablo[en_iyi]:.4f}")
    (args.cikti / "esik.json").write_text(json.dumps(sonuc, indent=1), encoding="utf-8")


def onyukleme(fark, rng):
    """Hasta farklarının ortalaması için %95 güven aralığı ve iki yönlü önyükleme p değeri."""
    fark = np.asarray(fark)
    ornek = fark[rng.integers(0, len(fark), (ONYUKLEME, len(fark)))].mean(1)
    p = 2 * min((ornek <= 0).mean(), (ornek >= 0).mean())
    return float(fark.mean()), float(np.percentile(ornek, 2.5)), float(np.percentile(ornek, 97.5)), float(min(p, 1.0))


def karsilastir(satirlar, esikler, onek=""):
    def olcu(ad, T):
        if ad == "et":
            return lambda s: et_esikli(s, T, onek)
        if ad == "ort":
            return lambda s: (float(s[onek + "wt"]) + float(s[onek + "tc"]) + et_esikli(s, T, onek)) / 3
        return lambda s: float(s[onek + ad])

    gruplar = {"hepsi": lambda s: True}
    gruplar.update({f"gizli={k}": (lambda k: lambda s: int(s["gizli_sayisi"]) == k)(k) for k in range(4)})
    gruplar.update({f"acik={V.bit_maskesi(a)}": (lambda b: lambda s: s["acik"] == b)(V.bit_maskesi(a)) for a in V.ACIK_KUMELER})
    rng = np.random.default_rng(0)
    cikti = []
    for grup, sec in gruplar.items():
        alt = [s for s in satirlar if sec(s)]
        for ad in ("ort", "wt", "tc", "et"):
            v = {m: hasta_ortalamasi([s for s in alt if s["model"] == m], olcu(ad, esikler.get(m, 0)))
                 for m in MODELLER}
            for m1, m2 in KARSILASTIRMALAR:
                ortak = sorted(set(v[m1]) & set(v[m2]))
                if not ortak:
                    continue
                fark, alt95, ust95, p = onyukleme([v[m1][h] - v[m2][h] for h in ortak], rng)
                cikti.append(dict(grup=grup, olcu=onek + ad, model1=m1, model2=m2,
                                  ort1=np.mean([v[m1][h] for h in ortak]), ort2=np.mean([v[m2][h] for h in ortak]),
                                  fark=fark, alt95=alt95, ust95=ust95, p=p, hasta=len(ortak)))
    return cikti


def komut_karsilastir(args):
    esikler = {m: v["T"] for m, v in json.loads((args.cikti / "esik.json").read_text()).items()}
    kaynak = args.cikti / ("test/test.csv" if args.bolum == "test" else "dogrulama-ortalama.csv")
    satirlar = satirlar_oku(kaynak)
    cikti = karsilastir(satirlar, esikler)
    if args.bolum == "test":
        cikti += karsilastir(satirlar, esikler, onek="y_")
    yol = args.cikti / (f"test/karsilastirma.csv" if args.bolum == "test" else "karsilastirma-dogrulama.csv")
    satirlar_yaz(yol, cikti)
    for r in cikti:
        if r["grup"] in ("hepsi", "gizli=1", "gizli=2", "gizli=3") and r["olcu"].endswith("ort"):
            print(f"{r['grup']:9} {r['olcu']:5} {r['model1']:>10} − {r['model2']:<10} {r['fark']:+.4f} "
                  f"[{r['alt95']:+.4f}, {r['ust95']:+.4f}] p={r['p']:.4f} (n={r['hasta']})")
    print("Yazıldı:", yol)


def komut_karistir(args):
    """Gizli sekansların μ/σ'sı başka bir hastanın aynı görünümdeki tahminiyle değiştirilir. Açık sekanslar,
    görüntüler ve μ'nün açık kanalları kendi hastasınındır. TTA 1 (iki koşul aynı düzende ölçülür)."""
    args.modeller = [m for m in args.modeller if m != "B"]
    o, cihaz, paket, modeller = ortam_ac(args)
    cekimler = paket.cekimler("dogrulama")[: 4 if args.deneme else None]
    kisiler = sorted({o["hasta"][c] for c in cekimler})
    random.Random(0).shuffle(kisiler)
    ilk = {}
    for c in cekimler:
        ilk.setdefault(o["hasta"][c], c)
    eslesme = {k: ilk[kisiler[(i + 1) % len(kisiler)]] for i, k in enumerate(kisiler)}  # kimse kendisiyle eşleşmez

    def gorunum(c):
        t = 0
        while not (g := V.gizleme_sec(c, 0, 1000 + t)):
            t += 1
        return g

    veri = V.Asama2Veri(o, paket)
    sonuc = {}
    for ad, istekler in (("ozgun", [(c, gorunum(c), False) for c in cekimler]),
                         ("karisik", [(c, gorunum(c), False, eslesme[o["hasta"][c]]) for c in cekimler])):
        sonuc[ad], _ = vakalari_olc(o, modeller, veri, istekler, cihaz, 1, args.isci)
    satirlar = []
    for a, b in zip(sonuc["ozgun"], sonuc["karisik"]):
        satirlar.append(dict(model=a["model"], cekim=a["cekim"], hasta=a["hasta"], acik=a["acik"],
                             **{f"ozgun_{k}": a[k] for k in ("wt", "tc", "et")},
                             **{f"karisik_{k}": b[k] for k in ("wt", "tc", "et")}))
    satirlar_yaz(args.cikti / "karistirma.csv", satirlar)
    rng = np.random.default_rng(0)
    for m in args.modeller:
        alt = [s for s in satirlar if s["model"] == m]
        for k in ("wt", "tc", "et"):
            v = hasta_ortalamasi(alt, lambda s: float(s[f"ozgun_{k}"]) - float(s[f"karisik_{k}"]))
            fark, a95, u95, p = onyukleme(list(v.values()), rng)
            print(f"{m:11} {k}: özgün − karışık = {fark:+.4f} [{a95:+.4f}, {u95:+.4f}] p={p:.4f}")


def komut_test(args):
    hedef = args.cikti / ("test-deneme" if args.deneme else "test")
    if hedef.exists() and not args.deneme:
        raise SystemExit(f"Kilitli test zaten yapılmış: {hedef}. Test bölmesi bir kez kullanılır.")
    esik_yolu = args.cikti / "esik.json"
    if not esik_yolu.is_file():
        raise SystemExit("Önce doğrulamada ET eşiği seçilmeli (esik komutu).")
    # Deneme, etiket kilidini açmadan doğrulama çekimleriyle yalnız kod yolunu sınar.
    o, cihaz, paket, modeller = ortam_ac(args, son_degerlendirme=not args.deneme)
    cekimler = paket.cekimler("dogrulama")[:2] if args.deneme else paket.cekimler("test")
    istekler = [(c, V.tumleyen(acik), False) for c in cekimler for acik in V.ACIK_KUMELER]
    satirlar, tavan = vakalari_olc(o, modeller, V.Asama2Veri(o, paket), istekler, cihaz, args.tta, args.isci, yerli=True)
    hedef.mkdir(parents=True, exist_ok=True)
    satirlar_yaz(hedef / "test.csv", satirlar)
    satirlar_yaz(hedef / "cozunurluk-tavani.csv", tavan)
    esikler = {m: v["T"] for m, v in json.loads(esik_yolu.read_text()).items()}
    satirlar_yaz(hedef / "karsilastirma.csv", karsilastir(satirlar, esikler) + karsilastir(satirlar, esikler, onek="y_"))
    for m in args.modeller:
        alt = [s for s in satirlar if s["model"] == m]
        for onek, ad in (("", "128³"), ("y_", "özgün")):
            ort = {k: np.mean(list(hasta_ortalamasi(alt, (lambda k: lambda s: et_esikli(s, esikler[m], onek)
                   if k == "et" else float(s[onek + k]))(k)).values())) for k in ("wt", "tc", "et")}
            print(f"{m:11} {ad:6} WT {ort['wt']:.4f} TC {ort['tc']:.4f} ET {ort['et']:.4f}")
    print("Çözünürlük tavanı (özgün ızgara):",
          " ".join(f"{k.upper()} {np.mean([float(t[k]) for t in tavan]):.4f}" for k in ("wt", "tc", "et")))
    print("Yazıldı:", hedef)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("komut", choices=("dogrulama", "esik", "karsilastir", "karistir", "test"))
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
         test=komut_test)[args.komut](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
