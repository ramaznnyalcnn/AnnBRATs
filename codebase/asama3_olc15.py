"""Aşama 3 ölçümü: doğrulamanın her çekiminde 15 açık alt kümenin hepsinde TTA'lı WT/TC/ET Dice'ı.

Modeller:
  --b        B türü modeller (ör. B-devam; 8 kanal: maskeli görüntüler + erişim). İlki taban kabul edilir.
  --hibrit   U-Hibrit / U-Hibrit-B klasörleri ya da en_iyi.pt dosyaları (asama3_hibrit.py).
  --uzmanlar t1n t1c t2w t2f uzmanları (isteğe bağlı). Verilirse her hibrit için bir de "yönlendirme" satırı
             hesaplanır: tek sekans açıksa o sekansın uzmanı, diğer durumlarda hibrit.
Her çekim bir kez okunur (dört sekans); gizleme bellekte uygulanır: gizli sekansın görüntüsü ve erişim kanalı 0.
Bu, Aşama 2 veri kümesinin gizli sekansı okumadan sıfır bırakmasıyla birebir aynıdır (z-skor sekans başına).

Çıktı (--cikti):
  olcum15.csv   model, cekim, hasta, acik (t1n t1c t2w t2f sırasıyla 0/1), gizli_sayisi, wt, tc, et, ort
  ozet15.json   model başına: hepsi ve gizli sayısına göre hasta düzeyi ortalamalar; tabana karşı eşleştirilmiş
                önyükleme (hasta düzeyi, 10 000 örnek) farkı, %95 GA ve p. Ayrıca alt küme başına ortalama.

  python asama3_olc15.py --paket P --cikti C --b sonuclar/asama2/B-devam --hibrit .../U-Hibrit \
      --uzmanlar sonuclar/asama3/U1-tam sonuclar/asama3/U4-tam sonuclar/asama3/U2-tam sonuclar/asama3/U3-tam
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import asama2_veri as V
from asama2_egitim import yukleyici
from asama2_model import UNet3B
from asama2_paket import asama1_ortami
from asama3_hibrit import UHibrit

M = len(V.SEKANSLAR)
ALT_KUMELER = [a for k in (1, 2, 3, 4) for a in itertools.combinations(range(M), k)]  # 15


def yerli_izgara(o, cihaz):
    """Özgün ızgaradaki her voksel için 128³ küpteki normalize koordinat (asama2_degerlendirme ile aynı tanım)."""
    g = o["geometri"]
    eksen = [(2 * (torch.arange(n, dtype=torch.float32) + 0.5 - b) / g["kenar"] - 1) for n, b in zip(g["sekil"], g["bas"])]
    d, h, w = torch.meshgrid(*eksen, indexing="ij")
    return torch.stack((w, h, d), -1)[None].to(cihaz)


def yerli_gercek(o, cekim, cihaz):
    seg = o["yerli"](cekim, "seg")[0]
    return V.bolgeler(torch.from_numpy(np.rint(seg).astype(np.uint8)).to(cihaz))[None] > 0.5


def b_yukle(yol, paket):
    yol = Path(yol)
    k = torch.load(yol if yol.suffix == ".pt" else yol / "en_iyi.pt", map_location="cpu", weights_only=True)
    if k["ust"]["paket"] != paket.ozet or k["ust"]["model"] != "B":
        raise ValueError(f"{yol}: başka paket ya da B dışı model.")
    a = k["ust"]["ayar"]
    m = UNet3B(V.KANAL["B"], a["taban"], a["seviye"], artik=a["artik"])
    m.load_state_dict(k["model"])
    ad = (yol.parent.name if yol.suffix == ".pt" else yol.name)
    return m, f"{ad}@e{k['epoch']}", k["ust"].get("uzman")


class HibritSarici(nn.Module):
    """tta_tahmin 8 kanallı x ile çağırır: x[:, :M] görüntü, x[:, M:] erişim (sabit, aynalamadan etkilenmez)."""

    def __init__(self, hibrit):
        super().__init__()
        self.hibrit = hibrit

    def forward(self, x):
        a = x[:, M:].flatten(2).amax(2).float()
        return self.hibrit(x[:, :M], a)


def hibrit_yukle(yol, paket):
    yol = Path(yol)
    k = torch.load(yol if yol.suffix == ".pt" else yol / "en_iyi.pt", map_location="cpu", weights_only=True)
    if k["ust"]["paket"] != paket.ozet or k["ust"]["model"] != "hibrit":
        raise ValueError(f"{yol}: başka paket ya da hibrit olmayan model.")
    a = k["ust"]["ayar"]
    iskelet = [UNet3B(V.KANAL["B"], a["taban"], a["seviye"]) for _ in range(M)]
    h = UHibrit(iskelet, UNet3B(V.KANAL["B"], a["taban"], a["seviye"]), a.get("genel", False),
                a.get("capraz", ()), a.get("capraz_bas", 4))
    h.load_state_dict(k["model"])
    ad = (yol.parent.name if yol.suffix == ".pt" else yol.name)
    return HibritSarici(h), f"{ad}@e{k['epoch']}"


def onyukleme(fark, g):
    ornek = torch.randint(len(fark), (10_000, len(fark)), generator=g)
    ort = fark[ornek].mean(1)
    alt, ust = torch.quantile(ort, torch.tensor([0.025, 0.975])).tolist()
    p = min(1.0, 2 * min((ort <= 0).float().mean().item(), (ort >= 0).float().mean().item()))
    return dict(fark=fark.mean().item(), ga=[alt, ust], p=p)


def ozetle(satirlar, cikti):
    # hasta düzeyi: (model, grup) → hasta → değerler
    gruplar = defaultdict(lambda: defaultdict(list))
    for s in satirlar:
        # "uzman" yalnız tek sekans görünümlerinde var: "hepsi" grubuna girmez.
        for grup in ((() if s["model"] == "uzman" else ("hepsi",)) + (f"gizli{s['gizli_sayisi']}", f"acik{s['acik']}")):
            gruplar[(s["model"], grup)][s["hasta"]].append(s)
    adlar = list(dict.fromkeys(s["model"] for s in satirlar))
    grup_adlari = list(dict.fromkeys(g for (_, g) in gruplar))
    kisiler = sorted(gruplar[(adlar[0], "hepsi")])

    def hd(ad, grup, k):
        h = gruplar[(ad, grup)]
        return torch.tensor([sum(s[k] for s in h[p]) / len(h[p]) for p in kisiler])

    g = torch.Generator().manual_seed(0)
    ozet = {}
    for ad in adlar:
        ozet[ad] = {}
        for grup in grup_adlari:
            if not gruplar[(ad, grup)]:
                continue
            olculer = [k for k in ("wt", "tc", "et", "ort", "y_wt", "y_tc", "y_et", "y_ort") if k in satirlar[0]]
            ozet[ad][grup] = {k: hd(ad, grup, k).mean().item() for k in olculer}
            if ad != adlar[0] and not grup.startswith("acik"):
                for k in olculer:
                    ozet[ad][grup][f"fark_{k}"] = onyukleme(hd(ad, grup, k) - hd(adlar[0], grup, k), g)
    (cikti / "ozet15.json").write_text(json.dumps(ozet, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nHasta düzeyi ortalama (n={len(kisiler)} hasta), taban {adlar[0]}:")
    for ad in adlar:
        parca = []
        for grup in ["hepsi", "gizli0", "gizli1", "gizli2", "gizli3"]:
            v = ozet[ad].get(grup)
            if v is None:
                continue
            f = v.get("fark_ort")
            parca.append(f"{grup} {v['ort']:.4f}" + (f" ({f['fark']:+.4f} [{f['ga'][0]:+.4f},{f['ga'][1]:+.4f}])" if f else "")
                         + (f" özgün {v['y_ort']:.4f}" if "y_ort" in v else ""))
        print(f"  {ad:28s} " + " · ".join(parca))
    return ozet


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paket", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--b", nargs="*", default=[])
    p.add_argument("--hibrit", nargs="*", default=[])
    p.add_argument("--uzmanlar", nargs="*", default=[])
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--cihaz", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deneme", action="store_true", help="2 doğrulama çekimi (test kilidi açılmaz)")
    p.add_argument("--bolum", choices=("dogrulama", "test"), default="dogrulama",
                   help="test: KİLİTLİ TEST, bir kez. Özgün zip gerekir; Dice ayrıca özgün 240×240×155 ızgarada.")
    p.add_argument("--seg-zip", type=Path,
                   help="Özgün zip yerine yalnız gereken seg üyelerini (aynı yol, aynı CRC) içeren küçük zip (Kaggle).")
    args = p.parse_args()
    if args.uzmanlar and len(args.uzmanlar) != M:
        raise ValueError("--uzmanlar dört klasör olmalı (t1n t1c t2w t2f).")
    cikti = args.cikti.resolve()
    test = args.bolum == "test"
    if test and not args.deneme:
        if (cikti / "olcum15.csv").exists():
            raise SystemExit(f"Kilitli test zaten yapılmış: {cikti}. Test bölmesi bir kez kullanılır.")
        os.environ["ASAMA1_SON_DEGERLENDIRME"] = "1"  # test etiketlerinin kilidi yalnız burada açılır
    cikti.mkdir(parents=True, exist_ok=True)
    o = asama1_ortami(cikti / "asama1-ortami", args.cihaz, korumali=False)
    if args.seg_zip:
        # Envanter ve bölme yukarıda tam arşivin manifestinden kuruldu; yalnız seg içeriği bu zip'ten okunur.
        # Üyeler özgün zip'teki adı ve CRC'yi taşıdığı için o["yerli"] aynı baytları aynı işlemle okur.
        from zipfile import ZipFile
        seg_arsivi = ZipFile(args.seg_zip)
        beklenen = {ad: crc for ad, crc, _ in json.loads(Path(o["ARSIV_MANIFESTI"]).read_text(encoding="utf-8"))["uyeler"]}
        if any(beklenen.get(u.filename) != u.CRC for u in seg_arsivi.infolist()):
            raise ValueError(f"{args.seg_zip}: üyeler özgün arşivin manifestiyle uyuşmuyor.")
        seg_adlari = set(seg_arsivi.namelist())
        asil_arsiv = o["veri_arsivi"]  # ad/CRC/boyut (önbellek dosya adları) hâlâ bundan gelir

        class SegArsivi:
            def __init__(self, asil):
                self.asil = asil

            def __getattr__(self, ad):
                return getattr(self.asil, ad)

            def read(self, ad):
                return seg_arsivi.read(ad) if ad in seg_adlari else self.asil.read(ad)

        o["veri_arsivi"] = lambda pid: SegArsivi(asil_arsiv(pid))
    cihaz = torch.device("cuda" if args.cihaz == "cuda" and torch.cuda.is_available() else "cpu")
    paket = V.Paket(args.paket.resolve())
    dogrulama = paket.cekimler("test" if test and not args.deneme else "dogrulama")[: 2 if args.deneme else None]
    izgara = yerli_izgara(o, cihaz) if test else None

    modeller = {}
    for d in args.b:
        m, ad, _ = b_yukle(d, paket)
        modeller[ad] = m.to(cihaz).eval()
    hibritler = []
    for d in args.hibrit:
        m, ad = hibrit_yukle(d, paket)
        modeller[ad] = m.to(cihaz).eval()
        hibritler.append(ad)
    uzmanlar = []
    for m_i, d in enumerate(args.uzmanlar):
        m, ad, uzman = b_yukle(d, paket)
        if uzman not in (None, V.SEKANSLAR[m_i]):
            raise ValueError(f"{d}: {uzman} uzmanı, {V.SEKANSLAR[m_i]} bekleniyordu.")
        uzmanlar.append((ad, m.to(cihaz).eval()))
    if not modeller:
        raise ValueError("En az bir --b ya da --hibrit modeli gerekli.")
    print("Modeller:", ", ".join(modeller), "| uzmanlar:", ", ".join(a for a, _ in uzmanlar) or "yok",
          f"| {len(dogrulama)} çekim × 15 alt küme × TTA-{args.tta}", flush=True)

    veri = V.Asama2Veri(o, paket)
    satirlar, t0 = [], time.time()
    for n, yigin in enumerate(yukleyici(veri, [(c, (), False) for c in dogrulama], 1, 0, cihaz), 1):
        c = yigin["cekim"][0]
        x_tam, hedef = V.girdi_kur(yigin, "B", cihaz)
        gercek = hedef > 0.5
        yerli_g = yerli_gercek(o, c, cihaz) if test else None
        for alt in ALT_KUMELER:
            a = torch.zeros(1, M, device=cihaz)
            a[0, list(alt)] = 1
            a5 = a[:, :, None, None, None]
            x = torch.cat((x_tam[:, :M] * a5, a5.expand(-1, -1, *x_tam.shape[2:])), 1)
            acik = "".join(str(int(v)) for v in a[0].tolist())
            ortak = dict(cekim=c, hasta=o["hasta"][c], acik=acik, gizli_sayisi=M - len(alt))

            def ekle(ad, olasilik):
                d = V.dice_skoru(V.ayrik(olasilik), gercek)[0].tolist()
                satir = dict(model=ad, **ortak, wt=d[0], tc=d[1], et=d[2], ort=sum(d) / 3)
                if test:
                    q = F.grid_sample(olasilik.float(), izgara, mode="bilinear", padding_mode="zeros", align_corners=False)
                    y = V.dice_skoru(V.ayrik(q), yerli_g)[0].tolist()
                    satir.update(y_wt=y[0], y_tc=y[1], y_et=y[2], y_ort=sum(y) / 3)
                satirlar.append(satir)

            olasilik = {}
            for ad, m in modeller.items():
                olasilik[ad] = V.tta_tahmin(m, x, args.tta)
                ekle(ad, olasilik[ad])
            if uzmanlar and len(alt) == 1:
                uad, um = uzmanlar[alt[0]]
                p_uzman = V.tta_tahmin(um, x, args.tta)
                ekle("uzman", p_uzman)
                for h in hibritler:
                    ekle(f"yonlendirme[{h}]", p_uzman)
            elif uzmanlar:
                for h in hibritler:
                    ekle(f"yonlendirme[{h}]", olasilik[h])
        if n % 10 == 0 or n == len(dogrulama):
            gecen = time.time() - t0
            print(f"{n}/{len(dogrulama)} çekim · {gecen / n:.1f} sn/çekim · kalan ~{gecen / n * (len(dogrulama) - n) / 60:.0f} dk",
                  flush=True)
            with (cikti / "olcum15.csv").open("w", newline="", encoding="utf-8") as f:
                yaz = csv.DictWriter(f, list(satirlar[0]))
                yaz.writeheader()
                yaz.writerows(satirlar)
    ozetle(satirlar, cikti)
    return 0


if __name__ == "__main__":
    sys.exit(main())
