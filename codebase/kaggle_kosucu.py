"""Aşama 1 koşularını Kaggle'da (T4 x2) çalıştırır: her ayar dosyası ayrı bir GPU'da, aynı anda.

Girdi olarak iki özel veri seti beklenir:
  brats-asama1-onbellek  onbellek.paket (eğitim ve doğrulama hacimleri, arşiv manifesti, envanter). İçerik
                         düz tar arşividir. Uzantı bilerek .tar değildir: Kaggle .tar'ı ve içindeki .pt.gz
                         dosyalarını açıp X.pt/tmpXXXX klasörlerine çevirir, defter de bunları okuyamaz.
  brats-asama1-kod       A-asama1.ipynb, gpu_pilotu.py, gorev.json, ayar/*.json, pilot/ (hazır referanslar)

gorev.json: {"ayarlar": ["ayar/a.json", {"ayar": "ayar/b.json", "ortam": {...}}], "sure_saat": 11.25}.
Girdiler GPU'lara sırayla dağıtılır, her GPU kendi kuyruğunu art arda koşturur. Sonuçlar /kaggle/working/codebase/
sonuclar altına, süre özeti /kaggle/working/kosu-ozeti.json dosyasına yazılır. Sıcaklık beklemesi kapalıdır.

Oturumlar arası sürdürme: Kaggle oturumu en fazla 12 saattir ve süresi dolan oturumun çıktısı güvenli değildir. Kosucu
koşuları sure_saat dolunca kendisi durdurur (defter her 100 adımda son.pt'ye ara kayıt yazar), oturum düzgün biter.
Sonraki oturumun çekirdeği öncekinin çıktısını kernel_sources ile girdi alır; girdideki her önceki kosu-ozeti.json'un
yanındaki codebase/sonuclar çalışma alanına kopyalanır ve koşular son.pt'den sürer.
"""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

GIRDI, CALISMA = Path("/kaggle/input"), Path("/kaggle/working")
ZIP_ADI = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip"


def bul(ad):
    for yol in GIRDI.rglob(ad):
        return yol
    raise FileNotFoundError(f"/kaggle/input altında {ad} yok")


def klasor(kok, ad):
    # Kaggle alt klasörleri zip olarak alır; açılmamışsa burada açılır.
    if (kok / ad).is_dir():
        return kok / ad
    hedef = CALISMA / "girdi" / ad
    shutil.unpack_archive(kok / f"{ad}.zip", hedef)
    return hedef


def gecici_disk():
    # Önbellek çıktıya kaydedilmesin diye /kaggle/working dışında, yeterince boş yeri olan bir diske açılır.
    for aday in (Path("/kaggle/temp"), Path("/tmp")):
        if aday.is_dir() and shutil.disk_usage(aday).free > 8 * 1024**3:
            return aday
    raise RuntimeError("Önbellek için 8 GB boş geçici disk yok")


def main():
    t0 = time.time()
    smi = shutil.which("nvidia-smi")
    if smi:
        print(subprocess.run([smi], capture_output=True, text=True).stdout, flush=True)
    print("CPU çekirdeği:", os.cpu_count(), "·", Path("/proc/meminfo").read_text().splitlines()[0], flush=True)
    import torch
    gpu_sayisi = torch.cuda.device_count()
    print("torch", torch.__version__, "· CUDA", torch.version.cuda, "· GPU:",
          [torch.cuda.get_device_name(i) for i in range(gpu_sayisi)], flush=True)
    if not gpu_sayisi:
        raise SystemExit("GPU yok: çekirdek hızlandırıcısız başladı (machine_shape / hesap doğrulaması).")
    try:
        import nibabel  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel"])

    veri = gecici_disk() / "veri"
    veri.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bul("onbellek.paket")) as tar:
        try:
            tar.extractall(veri, filter="data")
        except TypeError:  # filter parametresi olmayan eski Python.
            tar.extractall(veri)
    acilis_sn = time.time() - t0
    print(f"Önbellek hazır: {veri / 'onbellek'} · {acilis_sn:.0f} sn", flush=True)

    kod_girdi = bul("gorev.json").parent
    kod = CALISMA / "codebase"
    kod.mkdir(exist_ok=True)
    for onceki in sorted(GIRDI.rglob("kosu-ozeti.json")):  # Önceki oturumların çıktıları (kernel_sources).
        if (onceki.parent / "codebase" / "sonuclar").is_dir():
            shutil.copytree(onceki.parent / "codebase" / "sonuclar", kod / "sonuclar", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.lock", "adim-tamam.json"))
            print("Önceki oturumun sonuçları alındı:", onceki.parent, flush=True)
    for ad in ("A-asama1.ipynb", "gpu_pilotu.py"):
        shutil.copy2(kod_girdi / ad, kod / ad)
    shutil.copytree(klasor(kod_girdi, "ayar"), kod / "ayar", dirs_exist_ok=True)
    if (kod_girdi / "pilot").is_dir() or (kod_girdi / "pilot.zip").is_file():
        shutil.copytree(klasor(kod_girdi, "pilot"), kod / "sonuclar" / "asama1-v4" / "pilot", dirs_exist_ok=True)
    # Her girdi "ayar/a.json" ya da {"ayar": "ayar/a.json", "ortam": {"ASAMA1_KOPYA_TESTI": "pilot/a"}} olabilir.
    # Girdiler GPU'lara sırayla dağıtılır; her GPU kendi kuyruğunu art arda koşturur.
    gorev = json.loads((kod_girdi / "gorev.json").read_text(encoding="utf-8"))
    gorevler = [(g, {}) if isinstance(g, str) else (g["ayar"], g.get("ortam", {})) for g in gorev["ayarlar"]]
    son_an = t0 + float(gorev.get("sure_saat", 11.25)) * 3600

    ortam = dict(os.environ, ASAMA1_ONBELLEK=str(veri / "onbellek"), ASAMA1_KAYNAK=str(veri / ZIP_ADI),
                 ASAMA1_SOGUMA="0")
    izleme = smi and subprocess.Popen([smi, "--query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
                               "--format=csv", "-l", "30"], stdout=(CALISMA / "gpu-izleme.csv").open("w"))
    sonuclar = {}

    def kuyruk(gpu, isler):
        if gpu:
            time.sleep(60)  # İki koşu ortak dosyaları (envanter, geometri) aynı anda yazmasın.
        for ayar, ek_ortam in isler:
            if time.time() >= son_an:
                sonuclar[ayar] = ("süre", 0)
                print(f"{Path(ayar).stem} süre dolduğu için başlatılmadı", flush=True)
                continue
            yontem = json.loads((kod / ayar).read_text(encoding="utf-8")).get("yontem", "karisim")
            komut = [sys.executable, "-u", str(kod / "gpu_pilotu.py"), yontem, "--kota-icinde", "--tam",
                     "--ayar-dosyasi", str(kod / ayar)]
            print(f"{Path(ayar).stem} GPU {gpu}'de başladı", flush=True)
            basla = time.time()
            with (CALISMA / f"{Path(ayar).stem}.out").open("a") as cikti:
                p = subprocess.Popen(komut, env=dict(ortam, **ek_ortam, CUDA_VISIBLE_DEVICES=str(gpu)),
                                     stdout=cikti, stderr=subprocess.STDOUT)
                try:
                    kod_ = p.wait(timeout=max(0, son_an - time.time()))
                except subprocess.TimeoutExpired:
                    # Son ara kayıt en fazla 100 adım geride; sonraki oturum oradan sürer.
                    p.terminate()
                    try:
                        p.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                    kod_ = "süre"
            sonuclar[ayar] = (kod_, round(time.time() - basla))
            print(f"{Path(ayar).stem} bitti (çıkış {kod_}, {sonuclar[ayar][1]} sn)", flush=True)

    gpu_sayisi = min(torch.cuda.device_count(), len(gorevler))
    is_parcaciklari = [threading.Thread(target=kuyruk, args=(g, gorevler[g::gpu_sayisi])) for g in range(gpu_sayisi)]
    for t in is_parcaciklari:
        t.start()
    yuk = []
    while any(t.is_alive() for t in is_parcaciklari):
        yuk.append(round(os.getloadavg()[0], 2))
        time.sleep(30)
    if izleme:
        izleme.terminate()

    ozet = dict(onbellek_acilis_sn=round(acilis_sn), kosular={})
    for ayar, _ in gorevler:
        ad = json.loads((kod / ayar).read_text(encoding="utf-8"))
        yol = kod / "sonuclar" / "asama1-v4" / ad.get("dizin", "tam") / ad["kosu"] / "epochlar.csv"
        satirlar = list(csv.DictReader(yol.open(encoding="utf-8"))) if yol.is_file() else []
        cikis, duvar = sonuclar.get(ayar, (None, None))
        ozet["kosular"][ad["kosu"]] = dict(cikis=cikis, duvar_sn=duvar,
                                           adim_sn=[round(float(r["egitim_adim_sn"]), 4) for r in satirlar if r["egitim_adim_sn"]])
    ozet["cpu_yuku_ort"] = round(sum(yuk) / max(len(yuk), 1), 2)
    (CALISMA / "kosu-ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1), flush=True)
    # Süre dolunca durdurulan koşu hata değildir; sonraki oturum sürdürür.
    return 0 if all(v[0] in (0, "süre") for v in sonuclar.values()) and len(sonuclar) == len(gorevler) else 1


if __name__ == "__main__":
    sys.exit(main())
