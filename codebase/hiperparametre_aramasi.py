"""Aşama 1 dinamik kaybı için rastgele hiperparametre araması.

Her deneme 128 eğitim / 32 doğrulama hastalık bir pilottur. Erken durma en az 8 epoch'tan önce devreye girmez:
gürültülü ET ölçüsü yüzünden yarım eğitilmiş bir ağ seçilmesin (P1'de 3. epoch seçilmişti). Ayarlar sabit tohumla örneklenir, denemeler
gpu_pilotu.py üzerinden kotalı systemd birimleri olarak koşar. Seçim ölçütü önceden sabittir:
doğrulamada (beyin MAE + ET MAE) / 2, en iyi epoch'ta. Arama kesilirse aynı komutla kaldığı yerden sürer;
tamamlanmış denemeler atlanır, yarım kalanlar kendi son kayıtlarından devam eder.

    python hiperparametre_aramasi.py --deneme 12 --paralel 3
"""
import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

DIZIN = Path(__file__).resolve().parent
PILOT = DIZIN / "sonuclar" / "asama1-v4" / "pilot"
AYARLAR = PILOT / "arama-ayarlari"

# Arama uzayı. (alt, üst, ölçek): "log" log-düzgün, "lin" düzgün örnekler.
UZAY = {
    "katsayi": (0.5, 10, "log"),   # dinamik terimin λ katsayısı
    "beta": (0.0, 1.0, "lin"),     # β-NLL
    "tumor": (1.0, 8.0, "lin"),    # tümör payının ağırlığı
    "et": (0.0, 8.0, "lin"),       # ET payının ek ağırlığı
    "lr": (1e-4, 1e-3, "log"),
    "wd": (0.01, 0.1, "log"),
    "dropout": (0.0, 0.2, "lin"),
    "derece": (0.0, 15.0, "lin"),  # döndürme
    "olcek": (0.0, 0.15, "lin"),
    "alan": (0.0, 0.2, "lin"),     # yavaş yoğunluk alanı genliği
    "dusurme": (0.10, 0.35, "lin"),  # açık yama düşürme oranı
}
# Deneme 0: tam eğitim için hazırlanan elle seçilmiş ayar (karşılaştırma noktası).
CAPA = dict(katsayi=3.0, beta=0.5, tumor=4.0, et=4.0, lr=3e-4, wd=0.05, dropout=0.1,
            derece=10.0, olcek=0.10, alan=0.10, dusurme=0.25)


def ornekle(rng):
    deger = {}
    for ad, (alt, ust, olcek) in UZAY.items():
        u = rng.random()
        deger[ad] = math.exp(math.log(alt) + u * (math.log(ust) - math.log(alt))) if olcek == "log" else alt + u * (ust - alt)
    return deger


def adim_ayari(kosu, h, epoch, sabir, en_az):
    return dict(yontem="temel", kosu=kosu, dizin="pilot", cekim=[128, 32], epoch=epoch, sabir=sabir, en_az_epoch=en_az,
                artirma=True, tum_dogrulama=False, beta=round(h["beta"], 4), dropout=round(h["dropout"], 4),
                wd=round(h["wd"], 5), lr=round(h["lr"], 6), lr_son=round(h["lr"] / 10, 7), isinma=200,
                artirma_v2=dict(derece=round(h["derece"], 2), olcek=round(h["olcek"], 4),
                                alan=round(h["alan"], 4), dusurme=round(h["dusurme"], 4)),
                dinamik=dict(tumor=round(h["tumor"], 3), et=round(h["et"], 3), isinma=[0, 0.5, 1],
                             katsayi=round(h["katsayi"], 3)))


def birim(kosu):
    return f"brats-asama1-{kosu}"


def calisiyor(kosu):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", birim(kosu)]).returncode == 0


def sonuc(kosu):
    yol = PILOT / kosu / "epochlar.csv"
    if not yol.is_file():
        return None
    satirlar = list(csv.DictReader(yol.open(encoding="utf-8")))
    if not satirlar:
        return None
    en_iyi = min(satirlar, key=lambda r: float(r["secim"]))
    return dict(epoch_sayisi=len(satirlar), en_iyi_epoch=int(en_iyi["epoch"]), secim=float(en_iyi["secim"]),
                mae=float(en_iyi["mae"]), et_mae=float(en_iyi["val_et_mae"]), val_nll=float(en_iyi["val_nll"]),
                kapsama90=float(en_iyi["coverage90"]))


def ozet_yaz(denemeler):
    satirlar = []
    for kosu, h in denemeler:
        s = sonuc(kosu)
        durum = ("tamam" if (PILOT / kosu / "adim-tamam.json").is_file() else
                 "koşuyor" if calisiyor(kosu) else "bekliyor" if s is None else "yarım")
        satirlar.append(dict(kosu=kosu, durum=durum, **{k: round(v, 6) for k, v in h.items()}, **(s or {})))
    satirlar.sort(key=lambda r: r.get("secim", math.inf))
    alanlar = ["kosu", "durum", *UZAY, "epoch_sayisi", "en_iyi_epoch", "secim", "mae", "et_mae", "val_nll", "kapsama90"]
    gecici = PILOT / "arama-sonuclari.csv.gecici"
    with gecici.open("w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=alanlar)
        yaz.writeheader()
        yaz.writerows(satirlar)
    gecici.replace(PILOT / "arama-sonuclari.csv")
    return satirlar


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deneme", type=int, default=12, help="Çapa dahil deneme sayısı.")
    p.add_argument("--paralel", type=int, default=3, help="Aynı anda koşan deneme sayısı.")
    p.add_argument("--tohum", type=int, default=2026)
    p.add_argument("--epoch", type=int, default=15)
    p.add_argument("--sabir", type=int, default=5)
    p.add_argument("--en-az-epoch", type=int, default=8)
    p.add_argument("--yalniz-yaz", action="store_true", help="Ayarları yaz ve çık, deneme başlatma.")
    args = p.parse_args()

    rng = random.Random(args.tohum)
    denemeler = [("arama-00", CAPA)] + [(f"arama-{i:02d}", ornekle(rng)) for i in range(1, args.deneme)]
    AYARLAR.mkdir(parents=True, exist_ok=True)
    for kosu, h in denemeler:
        yol = AYARLAR / f"{kosu}.json"
        ayar = adim_ayari(kosu, h, args.epoch, args.sabir, args.en_az_epoch)
        if yol.is_file() and json.loads(yol.read_text(encoding="utf-8")) != ayar:
            raise SystemExit(f"{yol} farklı bir ayar içeriyor; aynı tohum ve sayılarla devam edin ya da dosyayı taşıyın.")
        yol.write_text(json.dumps(ayar, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(denemeler)} deneme ayarı: {AYARLAR}", flush=True)
    if args.yalniz_yaz:
        return 0

    sira = [k for k, _ in denemeler if not (PILOT / k / "adim-tamam.json").is_file()]
    while sira or any(calisiyor(k) for k, _ in denemeler):
        while sira and sum(calisiyor(k) for k, _ in denemeler) < args.paralel:
            kosu = sira.pop(0)
            if calisiyor(kosu):
                continue
            kod = subprocess.call([sys.executable, str(DIZIN / "gpu_pilotu.py"), "temel", "--tam",
                                   "--ayar-dosyasi", str(AYARLAR / f"{kosu}.json")])
            print(time.strftime("%H:%M"), kosu, "başlatıldı" if kod == 0 else f"başlatılamadı (çıkış {kod})", flush=True)
            time.sleep(60)  # İki koşunun önbelleği aynı anda doldurması yerine sırayla açılması için.
        ozet_yaz(denemeler)
        time.sleep(120)
    satirlar = ozet_yaz(denemeler)
    print("\nArama bitti · seçim ölçütüne göre sıralı:")
    for r in satirlar[:5]:
        print(f"  {r['kosu']}  seçim {r.get('secim', float('nan')):.4f}  MAE {r.get('mae', float('nan')):.4f}  "
              f"ET {r.get('et_mae', float('nan')):.4f}  λ {r['katsayi']:.2f}  β {r['beta']:.2f}  ({r['durum']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
