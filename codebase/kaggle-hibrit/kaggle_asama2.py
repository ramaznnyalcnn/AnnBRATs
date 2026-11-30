"""Aşama 2/3 işlerini Kaggle'da (T4 x2) çalıştırır (Aşama 3 hibrit için uyarlanmış kopya): GPU başına bir kuyruk, işler sırayla dağıtılır.

Girdi veri setleri:
  brats-asama1-onbellek  onbellek.paket (Aşama 1 ile aynı: eğitim ve doğrulama hacimleri, manifest, envanter)
  brats-asama2-paket     asama2-paket.paket (tar): manifest.json ve çekim başına bir .pt. Kaggle bir veri setinde
                         en çok 1000 dosya kabul ettiği için 1251 çekim tek arşivde yüklenir. Girdide düz bir paket
                         klasörü (manifest.json yanında çekimler) varsa arşiv yerine o salt okunur kullanılır.
  brats-asama2-kod       A-asama1.ipynb, asama2_*.py, gorev.json

gorev.json: {"isler": [{"ad": "B", "komut": ["asama2_egitim.py", "--model", "B", "--paket", "{PAKET}",
                                            "--cikti", "{SONUC}/B"]}, ...], "sure_saat": 11.25}
{PAKET} açılmış paket klasörüne, {SONUC} /kaggle/working/codebase/sonuclar/asama2'ye çevrilir.

Sürdürme: süre dolunca kosucu işi SIGTERM ile durdurur; asama2_egitim.py o adımda son.pt yazar ve çıkar. Sonraki
oturumun çekirdeği öncekinin çıktısını kernel_sources ile alır; codebase/sonuclar çalışma alanına kopyalanır ve iş
son.pt'den sürer. Bitmiş eğitimi yeniden başlatmak zararsızdır: son.pt "tamamlandi" der ve hemen çıkar.

Yerel kullanım (Kaggle dışı bir GPU'da, ör. RTX 4050): üç veri seti bir klasöre indirilir ve
  ASAMA2_GIRDI=<indirilenler> ASAMA2_CALISMA=<çalışma klasörü> python kaggle_asama2.py
Arşivler <çalışma>/veri altına bir kez açılır (ASAMA2_VERI ile değiştirilebilir); sonraki çalıştırmalar açmayı
atlar. Sonuçlar <çalışma>/codebase/sonuclar/asama2 altında kalır; aynı komut yarıda kalan eğitimi son.pt'den sürer.
Ctrl-C eğitime de iletilir; asama2_egitim.py o adımda son.pt yazıp çıkar.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

GIRDI = Path(os.getenv("ASAMA2_GIRDI", "/kaggle/input")).expanduser()
CALISMA = Path(os.getenv("ASAMA2_CALISMA", "/kaggle/working")).expanduser()
ZIP_ADI = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip"
KOD_DOSYALARI = ("A-asama1.ipynb", "asama2_paket.py", "asama2_veri.py", "asama2_model.py", "asama2_egitim.py",
                 "asama2_degerlendirme.py", "asama3_hibrit.py")
# Oturum süresi üst sınırı (saat). İzleyici her oturumda kalan Kaggle kotasına göre bu satırı yeniden yazar.
SURE_SAAT_UST = None
# Görev listesinin üzerine yazılacak işler (JSON listesi). İzleyici, sonraki oturumlarda yalnız gereken işi koşturmak için yazar.
GOREV_UST = None


def bul(ad):
    for yol in GIRDI.rglob(ad):
        return yol
    raise FileNotFoundError(f"/kaggle/input altında {ad} yok")


def gecici_disk(gereken_gb):
    for aday in (Path("/kaggle/temp"), Path("/tmp")):
        if aday.is_dir() and shutil.disk_usage(aday).free > gereken_gb * 1024**3:
            return aday
    raise RuntimeError(f"Önbellek ve paket için {gereken_gb} GB boş geçici disk yok")


def paket_bul():
    """Düz yüklenmiş paket: hücre ızgarası bilgisi ve çekim listesi olan manifest.json'ın klasörü."""
    for yol in sorted(GIRDI.rglob("manifest.json")):
        try:
            m = json.loads(yol.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "hucre_voksel" in m and "cekimler" in m:
            return yol.parent
    return None


def ac(arsiv, hedef):
    """Arşivi bir kez açar: aynı arşiv (ad, boyut, değişiklik zamanı) daha önce tamamen açıldıysa atlar."""
    imza = f"{arsiv.name} {arsiv.stat().st_size} {arsiv.stat().st_mtime_ns}"
    isaret = hedef / f".acildi-{arsiv.name}"
    if isaret.exists() and isaret.read_text() == imza:
        print(f"{arsiv.name} zaten açık, atlandı", flush=True)
        return
    with tarfile.open(arsiv) as tar:
        try:
            tar.extractall(hedef, filter="data")
        except TypeError:
            tar.extractall(hedef)
    isaret.write_text(imza)


def main():
    t0 = time.time()
    smi = shutil.which("nvidia-smi")
    import torch
    gpu_sayisi = torch.cuda.device_count()
    print("torch", torch.__version__, "· GPU:", [torch.cuda.get_device_name(i) for i in range(gpu_sayisi)], flush=True)
    if not gpu_sayisi:
        raise SystemExit("GPU yok: çekirdek hızlandırıcısız başladı.")
    try:
        import nibabel  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel"])

    if os.getenv("ASAMA2_VERI"):
        veri = Path(os.environ["ASAMA2_VERI"]).expanduser()
    elif GIRDI == Path("/kaggle/input"):
        veri = gecici_disk(14) / "veri"  # önbellek ~3,5 GB + paket ~7,2 GB, açılmış
    else:  # yerelde /tmp çoğu zaman RAM'dedir; açılan veri çalışma klasöründe kalsın
        veri = CALISMA / "veri"
    veri.mkdir(parents=True, exist_ok=True)
    ac(bul("onbellek.paket"), veri)
    paket = paket_bul()
    if paket is None:
        ac(bul("asama2-paket.paket"), veri)
        paket = veri / "asama2-paket"
    print("Paket:", paket, flush=True)
    print(f"Önbellek ve paket hazır · {time.time() - t0:.0f} sn", flush=True)

    gorev_adi = os.getenv("ASAMA2_GOREV", "gorev-hibrit.json")  # yerelde ör. gorev-yerel.json
    kod_girdi = bul(gorev_adi).parent
    kod = CALISMA / "codebase"
    kod.mkdir(parents=True, exist_ok=True)
    for onceki in sorted(GIRDI.rglob("kosu-ozeti.json")):
        if (onceki.parent / "codebase" / "sonuclar").is_dir():
            shutil.copytree(onceki.parent / "codebase" / "sonuclar", kod / "sonuclar", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.lock", "*.tmp", "asama1-ortami"))
            print("Önceki oturumun sonuçları alındı:", onceki.parent, flush=True)
    for ad in KOD_DOSYALARI:
        if (kod_girdi / ad).exists():
            shutil.copy2(kod_girdi / ad, kod / ad)
    gorev = json.loads((kod_girdi / gorev_adi).read_text(encoding="utf-8"))
    if GOREV_UST is not None:
        gorev["isler"] = GOREV_UST
        print("Görev listesi oturuma özel:", [i["ad"] for i in GOREV_UST], flush=True)
    sonuc_dizini = kod / "sonuclar" / "asama2"
    sonuc_dizini.mkdir(parents=True, exist_ok=True)
    sure_saat = float(gorev.get("sure_saat", 11.25))
    if SURE_SAAT_UST is not None:
        sure_saat = min(sure_saat, float(SURE_SAAT_UST))
    print(f"Oturum süresi: {sure_saat:.2f} saat", flush=True)
    son_an = t0 + sure_saat * 3600
    ortam = dict(os.environ, ASAMA1_ONBELLEK=str(veri / "onbellek"), ASAMA1_KAYNAK=str(veri / ZIP_ADI),
                 ASAMA1_SOGUMA="0")
    izleme = smi and subprocess.Popen([smi, "--query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu",
                                       "--format=csv", "-l", "60"], stdout=(CALISMA / "gpu-izleme.csv").open("w"))
    sonuclar = {}

    def kuyruk(gpu, isler):
        if gpu:
            time.sleep(60)  # iki iş Aşama 1 ortamının ortak dosyalarını aynı anda yazmasın
        for is_ in isler:
            ad = is_["ad"]
            if time.time() >= son_an:
                sonuclar[ad] = ("süre", 0)
                print(f"{ad} süre dolduğu için başlatılmadı", flush=True)
                continue
            komut = [sys.executable, "-u"] + [a.replace("{PAKET}", str(paket)).replace("{SONUC}", str(sonuc_dizini))
                                              .replace("{KOD}", str(kod_girdi))
                                              for a in is_["komut"]]
            komut[2] = str(kod / komut[2])
            print(f"{ad} GPU {gpu}'de başladı: {' '.join(komut[2:])}", flush=True)
            basla = time.time()
            with (CALISMA / f"{ad}.out").open("a") as cikti:
                p = subprocess.Popen(komut, cwd=kod, env=dict(ortam, CUDA_VISIBLE_DEVICES=str(gpu)),
                                     stdout=cikti, stderr=subprocess.STDOUT)
                try:
                    durum = p.wait(timeout=max(0, son_an - time.time()))
                except subprocess.TimeoutExpired:
                    p.terminate()  # asama2_egitim.py SIGTERM'de son.pt yazıp çıkar
                    try:
                        p.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                    durum = "süre"
            sonuclar[ad] = (durum, round(time.time() - basla))
            print(f"{ad} bitti (çıkış {durum}, {sonuclar[ad][1]} sn)", flush=True)

    isler = gorev["isler"]
    gpu_sayisi = min(gpu_sayisi, len(isler))
    parcalar = [threading.Thread(target=kuyruk, args=(g, isler[g::gpu_sayisi])) for g in range(gpu_sayisi)]
    for t in parcalar:
        t.start()
    for t in parcalar:
        t.join()
    if izleme:
        izleme.terminate()
    ozet = dict(isler={ad: dict(cikis=v[0], duvar_sn=v[1]) for ad, v in sonuclar.items()},
                toplam_dk=round((time.time() - t0) / 60))
    (CALISMA / "kosu-ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1), flush=True)
    return 0 if all(v[0] in (0, "süre") for v in sonuclar.values()) and len(sonuclar) == len(isler) else 1


if __name__ == "__main__":
    sys.exit(main())
