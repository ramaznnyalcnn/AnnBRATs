"""Aşama 3 kilitli testini Kaggle'da (tek T4) çalıştırır. Komut ve protokol docs/TEST.md ile aynıdır.

Girdi veri setleri:
  brats-asama1-onbellek    onbellek.paket (arşiv manifesti ve envanter; bölme buradan kurulur)
  brats-asama2-paket       asama2-paket.paket (tar; test çekimleri dahil 1251 çekim)
  brats-asama3-test-girdi  7 ağırlık (docs/TEST.md'deki adlarla), test-seg.paket, test-onbellek.paket, kod dosyaları

test-seg.paket (zip; Kaggle .zip uzantısını açıp .nii.gz'leri çözdüğü için .paket adıyla), özgün BraTS zip'inden yalnız 188 test çekiminin ve deneme için ilk 2 doğrulama çekiminin seg
üyelerini aynı ad ve CRC ile taşır (13 GB yerine ~10 MB). asama3_olc15.py --seg-zip bunu manifestle denetler.

KIP = "deneme": 2 doğrulama çekimi, test kilidini açmaz (docs/TEST.md §1).
KIP = "test":   KİLİTLİ TEST, bir kez (docs/TEST.md §2). Yalnız deneme temiz geçtikten sonra.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

KIP = "test"

GIRDI = Path("/kaggle/input")
CALISMA = Path("/kaggle/working")
ZIP_ADI = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip"
KOD_DOSYALARI = ("A-asama1.ipynb", "asama2_paket.py", "asama2_veri.py", "asama2_model.py", "asama2_egitim.py",
                 "asama3_hibrit.py", "asama3_olc15.py")
AGIRLIKLAR = {"B-devam": "B-devam.pt", "U-Hibrit-B": "U-Hibrit-B.pt", "U-Hibrit": "U-Hibrit.pt",
              "U1-tam": "U1-tam.pt", "U4-tam": "U4-tam.pt", "U2-tam": "U2-tam.pt", "U3-tam": "U3-tam.pt"}


def bul(ad):
    for yol in GIRDI.rglob(ad):
        return yol
    raise FileNotFoundError(f"/kaggle/input altında {ad} yok")


def ac(arsiv, hedef):
    with tarfile.open(arsiv) as tar:
        try:
            tar.extractall(hedef, filter="data")
        except TypeError:
            tar.extractall(hedef)


def main():
    if KIP not in ("deneme", "test"):
        raise SystemExit(f"Geçersiz KIP: {KIP}")
    t0 = time.time()
    import torch
    print("torch", torch.__version__, "· GPU:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
          "· KIP:", KIP, flush=True)
    if not torch.cuda.device_count():
        raise SystemExit("GPU yok: çekirdek hızlandırıcısız başladı.")
    try:
        import nibabel  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel"])

    veri = Path("/kaggle/temp" if Path("/kaggle/temp").is_dir() else "/tmp") / "veri"
    veri.mkdir(parents=True, exist_ok=True)
    ac(bul("onbellek.paket"), veri)
    # brats-asama1-onbellek yalnız eğitim ve doğrulama hacimlerini taşır; 188 test çekiminin 4 sekansı (seg yok)
    # yerel önbellekten aynı dosya adlarıyla buraya eklenir.
    ac(bul("test-onbellek.paket"), veri)
    ac(bul("asama2-paket.paket"), veri)
    paket = veri / "asama2-paket"
    print(f"Önbellek ve paket açıldı · {time.time() - t0:.0f} sn", flush=True)

    girdi = bul("test-seg.paket").parent
    kod = CALISMA / "codebase"
    kod.mkdir(parents=True, exist_ok=True)
    for ad in KOD_DOSYALARI:
        shutil.copy2(girdi / ad, kod / ad)
    agirlik = CALISMA / "agirliklar"  # olc15 model adını klasör adından alır
    for klasor, dosya in AGIRLIKLAR.items():
        (agirlik / klasor).mkdir(parents=True, exist_ok=True)
        hedef = agirlik / klasor / "en_iyi.pt"
        if not hedef.exists():
            hedef.symlink_to(girdi / dosya)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=girdi, check=True)

    cikti = CALISMA / ("test15" if KIP == "test" else "test15-deneme")
    komut = [sys.executable, "-u", str(kod / "asama3_olc15.py"), "--bolum", "test", "--paket", str(paket),
             "--cikti", str(cikti), "--seg-zip", str(girdi / "test-seg.paket"),
             "--b", str(agirlik / "B-devam"),
             "--hibrit", str(agirlik / "U-Hibrit-B"), str(agirlik / "U-Hibrit"),
             "--uzmanlar", *(str(agirlik / a) for a in ("U1-tam", "U4-tam", "U2-tam", "U3-tam"))]
    if KIP == "deneme":
        komut.insert(5, "--deneme")
    ortam = dict(os.environ, ASAMA1_ONBELLEK=str(veri / "onbellek"), ASAMA1_KAYNAK=str(veri / ZIP_ADI),
                 ASAMA1_SOGUMA="0")
    print(" ".join(komut[2:]), flush=True)
    with (CALISMA / f"{cikti.name}.log").open("w") as gunluk:
        p = subprocess.Popen(komut, cwd=kod, env=ortam, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for satir in p.stdout:
            print(satir, end="", flush=True)
            gunluk.write(satir)
        durum = p.wait()
    print(f"Bitti: çıkış {durum} · {(time.time() - t0) / 60:.0f} dk", flush=True)
    return durum


if __name__ == "__main__":
    sys.exit(main())
