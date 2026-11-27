"""Gece zinciri: tümör ağırlığı ek denemeleri, P1/P2 mimari kararı, ardından tam eğitim (F-T).

Gereğinden fazla koşu yapılmaz; tam eğitimin süresi korunur.

1. Ek denemeler rastgele aramanın kazananının (arama-03) ayarıdır, yalnız tümör ağırlığı değişir (aramada aralık
   1–8'di, kazanan 7,86 ile sınırdaydı, skorla sıra korelasyonu −0,80'di). Sırayla 10, 12, 16 denenir; bir
   sonraki deneme yalnız öncekinin o ana kadarki en iyi pilot skorunu geçmesi durumunda koşar. Geçemezse ek
   denemeler biter. Aynı anda en fazla iki pilot deneme koşar (sürdürülen arama-02 dahil; üç paralel deneme bu
   makinede OOM'a düşmüştü). Düşen deneme kendi son kaydından en fazla üç kez sürdürülür.
2. Mimari kararı tam eğitimden önce, önceden sabit kuralla verilir. Kaggle'daki p2-govde (arama-03 + CNN gövdesi)
   ile p1-tohum7 (arama-03, tohum 7) sonuçları kullanılır. Tohum gürültüsü |arama-03 − p1-tohum7|'dür. P2 yalnız
   arama-03'ü bu gürültüden büyük bir farkla ve bütün P1 pilotlarının en iyisini geçerse seçilir; o zaman tam
   eğitim arama-03 ayarı + gövde ile koşar. Aksi halde (Kaggle sonucu yoksa da) en iyi P1 pilotunun ayarıyla.
3. Tam eğitim: bütün eğitim hastaları, en fazla 40 epoch, sabır 5, en az 8 epoch; ağırlık çürümesi yarıya
   (pilotta güçlü düzenlileştirme kayırıldığı için bir kademe yumuşatma). Kendi systemd biriminde koşar.
4. Aynı ayarla çapraz eğitimler F-A ve F-B (eğitim hastalarının iki yarısı) Kaggle'da iki T4'te aynı anda başlatılır;
   Aşama 2'ye giden çıktı paketi bunlardan üretilir. Eğitim sonrası 28 koşul taraması bunlarda kapalıdır. Kaggle
   adımı başarısız olursa günlüğe yazılır, yerel tam eğitim yine başlar.

    python gece_zinciri.py            # arka planda systemd birimi olarak başlatır
    python gece_zinciri.py --kuru     # yalnız mevcut sonuçlarla kararı ve tam eğitim ayarını yazdırır
"""
import argparse
import csv
import json
import shutil
from pathlib import Path
import subprocess
import sys
import time

DIZIN = Path(__file__).resolve().parent
PILOT = DIZIN / "sonuclar" / "asama1-v4" / "pilot"
AYARLAR = PILOT / "arama-ayarlari"
TAM_AYAR = DIZIN / "sonuclar" / "asama1-v4" / "tam-ayarlari" / "dinamik-tam.json"
GUNLUK = DIZIN / "sonuclar" / "asama1-v4" / "gece-zinciri.log"
TEMEL_DENEME, EK_TUMOR = "arama-03", (10, 12)  # ek-t16 26.11 kullanıcı kararıyla koşulmadı
PARALEL, DENEME_HAKKI = 2, 3
ARAMA_BIRIMLERI = ("brats-asama1-arama", "brats-asama1-arama-devam")
KAGGLE = Path.home() / ".local" / "bin" / "kaggle"
KAGGLE_CEKIRDEK = "ramaznnyalcnn/brats-asama1-pilot"
KAGGLE_CIKTI = Path.home() / "kaggle-yukleme" / "ciktilar" / "pilot-v1"
KAGGLE_PILOT = KAGGLE_CIKTI / "codebase" / "sonuclar" / "asama1-v4" / "pilot"


def yaz(*metin):
    satir = time.strftime("%d.%m %H:%M ") + " ".join(str(m) for m in metin)
    print(satir, flush=True)
    with GUNLUK.open("a", encoding="utf-8") as f:
        f.write(satir + "\n")


def etkin(birim):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", birim]).returncode == 0


def kosan_pilotlar():
    cikti = subprocess.run(["systemctl", "--user", "list-units", "--state=active", "--plain", "--no-legend",
                            "brats-asama1-arama-*.service", "brats-asama1-ek-*.service"],
                           capture_output=True, text=True).stdout
    return [s.split()[0] for s in cikti.splitlines() if s.strip() and "arama-devam" not in s]


def tamam(kosu, kok=PILOT):
    return (kok / kosu / "adim-tamam.json").is_file()


def en_iyi_secim(kosu, kok=PILOT):
    satirlar = list(csv.DictReader((kok / kosu / "epochlar.csv").open(encoding="utf-8")))
    return min(float(r["secim"]) for r in satirlar)


def p1_siralamasi():
    return sorted((en_iyi_secim(d.name), d.name) for d in PILOT.iterdir()
                  if d.is_dir() and d.name.startswith(("arama-", "ek-")) and tamam(d.name))


def ek_ayari(t):
    ayar = json.loads((AYARLAR / f"{TEMEL_DENEME}.json").read_text(encoding="utf-8"))
    ayar["kosu"] = f"ek-t{t}"
    ayar["dinamik"]["tumor"] = float(t)
    yol = AYARLAR / f"{ayar['kosu']}.json"
    if not yol.is_file():
        yol.write_text(json.dumps(ayar, ensure_ascii=False, indent=1), encoding="utf-8")
    elif json.loads(yol.read_text(encoding="utf-8")) != ayar:
        raise SystemExit(f"{yol} farklı bir ayar içeriyor.")
    return yol


def deneme_kos(yol):
    # Koşmakta olan deneme beklenir; düşen deneme kendi kaydından sürdürülür.
    kosu, hak = yol.stem, DENEME_HAKKI
    while not tamam(kosu):
        if not etkin(f"brats-asama1-{kosu}"):
            if hak == 0:
                yaz(kosu, "deneme hakkı bitti")
                return False
            while len(kosan_pilotlar()) >= PARALEL:
                time.sleep(120)
            hak -= 1
            kod = subprocess.call([sys.executable, str(DIZIN / "gpu_pilotu.py"), "temel", "--tam",
                                   "--ayar-dosyasi", str(yol)])
            yaz(kosu, "başlatıldı" if kod == 0 else f"başlatılamadı (çıkış {kod})")
            time.sleep(60)
        time.sleep(120)
    return True


def kaggle_sonucu():
    # Kaggle pilotlarının çıktısı yoksa ve çekirdek bittiyse indirilir.
    if tamam("p2-govde", KAGGLE_PILOT) and tamam("p1-tohum7", KAGGLE_PILOT):
        return True
    durum = subprocess.run([str(KAGGLE), "kernels", "status", KAGGLE_CEKIRDEK], capture_output=True, text=True).stdout
    if "COMPLETE" in durum:
        KAGGLE_CIKTI.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(KAGGLE), "kernels", "output", KAGGLE_CEKIRDEK, "-p", str(KAGGLE_CIKTI)],
                       capture_output=True, text=True)
    return tamam("p2-govde", KAGGLE_PILOT) and tamam("p1-tohum7", KAGGLE_PILOT)


def mimari_karari():
    siralama = p1_siralamasi()
    en_iyi_p1, en_iyi_ad = siralama[0]
    if not kaggle_sonucu():
        return False, en_iyi_ad, "Kaggle pilot sonucu yok; P1"
    temel, tekrar = en_iyi_secim(TEMEL_DENEME), en_iyi_secim("p1-tohum7", KAGGLE_PILOT)
    p2 = en_iyi_secim("p2-govde", KAGGLE_PILOT)
    gurultu = abs(temel - tekrar)
    secildi = p2 < temel - gurultu and p2 < en_iyi_p1
    aciklama = (f"P2 {p2:.4f} · arama-03 {temel:.4f} · tohum tekrarı {tekrar:.4f} (gürültü {gurultu:.4f}) · "
                f"en iyi P1 {en_iyi_ad} {en_iyi_p1:.4f} → {'P2 (gövde)' if secildi else 'P1'}")
    return secildi, (TEMEL_DENEME if secildi else en_iyi_ad), aciklama


KAGGLE_KOD = Path.home() / "kaggle-yukleme" / "kod"
KAGGLE_CAPRAZ = Path.home() / "kaggle-yukleme" / "capraz"


def kaggle_capraz_baslat(tam):
    # F-A ve F-B: tam eğitimle aynı ayar, eğitim hastalarının yalnız bir yarısı, Kaggle'da iki T4'te aynı anda.
    # Eğitim sonrası 28 koşul taraması kapalıdır (F-A − F-B farkı epoch başına doğrulamada zaten ölçülür).
    for ad in ("A-asama1.ipynb", "gpu_pilotu.py"):
        shutil.copy2(DIZIN / ad, KAGGLE_KOD / ad)
    shutil.copy2(DIZIN / "kaggle_kosucu.py", KAGGLE_CAPRAZ / "kaggle_kosucu.py")
    ayarlar = []
    for y in "AB":
        ayar = json.loads(json.dumps(tam))
        ayar.update(kosu=f"F-{y}", dizin=f"capraz-{y}", yari=y, tum_dogrulama=False)
        (KAGGLE_KOD / "ayar" / f"F-{y}.json").write_text(json.dumps(ayar, ensure_ascii=False, indent=1), encoding="utf-8")
        ayarlar.append(f"ayar/F-{y}.json")
    (KAGGLE_KOD / "gorev.json").write_text(json.dumps(dict(ayarlar=ayarlar, sure_saat=11.25)), encoding="utf-8")
    kaggle = lambda *a: subprocess.run([str(KAGGLE), *a], capture_output=True, text=True)
    yuk = kaggle("datasets", "version", "-p", str(KAGGLE_KOD), "--dir-mode", "zip", "-m", "F-A ve F-B")
    if yuk.returncode:
        raise RuntimeError("kod veri seti yüklenemedi: " + yuk.stdout[-300:] + yuk.stderr[-300:])
    time.sleep(60)
    for _ in range(40):
        if kaggle("datasets", "status", "ramaznnyalcnn/brats-asama1-kod").stdout.strip().endswith("ready"):
            break
        time.sleep(30)
    time.sleep(30)
    if "ayar/F-B.json" not in kaggle("datasets", "files", "ramaznnyalcnn/brats-asama1-kod").stdout:
        raise RuntimeError("kod veri setinde F-A/F-B ayarları görünmüyor")
    it = kaggle("kernels", "push", "-p", str(KAGGLE_CAPRAZ), "--accelerator", "NvidiaTeslaT4", "-t", "43200")
    if it.returncode or "successfully" not in it.stdout:
        raise RuntimeError("çekirdek gönderilemedi: " + it.stdout[-300:] + it.stderr[-300:])


def tam_ayar(kosu, govde):
    ayar = json.loads((AYARLAR / f"{kosu}.json").read_text(encoding="utf-8"))
    for anahtar in ("cekim", "tum_dogrulama"):
        ayar.pop(anahtar, None)
    ayar.update(kosu="dinamik-tam", dizin="tam", epoch=40, sabir=5, en_az_epoch=8, wd=round(ayar["wd"] / 2, 5))
    if govde:
        ayar["govde"] = True
    return ayar


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--icinde", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--kuru", action="store_true", help="Hiçbir şey başlatma; kararı ve tam eğitim ayarını yazdır.")
    args = p.parse_args()

    if args.kuru:
        for s, k in p1_siralamasi()[:5]:
            print(f"  {k}  seçim {s:.4f}")
        govde, kosu, aciklama = mimari_karari()
        print(aciklama)
        print(json.dumps(tam_ayar(kosu, govde), ensure_ascii=False, indent=1))
        return 0
    if not args.icinde:
        return subprocess.call(["systemd-run", "--user", "--unit=brats-asama1-gece-zinciri", "--collect",
                                "--property=Type=exec", "systemd-inhibit", "--what=sleep:idle",
                                "--who=brats-asama1", "--why=Aşama 1 gece zinciri",
                                sys.executable, "-u", str(Path(__file__).resolve()), "--icinde"])

    yaz("zincir (koşullu ek denemeler + P1/P2 kararı) başladı")
    while etkin(ARAMA_BIRIMLERI[0]):
        time.sleep(120)
    gecilecek = min(en_iyi_secim(k) for k in (d.name for d in PILOT.iterdir() if d.name.startswith("arama-") and tamam(d.name)))
    for t in EK_TUMOR:
        yol = ek_ayari(t)
        if not deneme_kos(yol):
            break
        skor = en_iyi_secim(yol.stem)
        if skor >= gecilecek:
            yaz(f"{yol.stem} {skor:.4f} en iyi {gecilecek:.4f}'ü geçemedi; kalan ek denemeler koşulmuyor")
            break
        yaz(f"{yol.stem} {skor:.4f} en iyiyi geçti ({gecilecek:.4f})")
        gecilecek = skor

    while any(etkin(b) for b in ARAMA_BIRIMLERI) or kosan_pilotlar():
        time.sleep(120)
    yaz("pilot sıralaması:", ", ".join(f"{k} {s:.4f}" for s, k in p1_siralamasi()[:6]))
    govde, kosu, aciklama = mimari_karari()
    yaz("mimari kararı:", aciklama)
    ayar = tam_ayar(kosu, govde)
    TAM_AYAR.parent.mkdir(parents=True, exist_ok=True)
    if TAM_AYAR.is_file() and json.loads(TAM_AYAR.read_text(encoding="utf-8")) != ayar:
        yaz(f"{TAM_AYAR} farklı bir ayar içeriyor; tam eğitim başlatılmadı")
        return 1
    TAM_AYAR.write_text(json.dumps(ayar, ensure_ascii=False, indent=1), encoding="utf-8")
    yaz("tam eğitim ayarı:", kosu, "+ gövde" if govde else "", "→", TAM_AYAR)
    try:
        kaggle_capraz_baslat(ayar)
        yaz("Kaggle'da F-A ve F-B başlatıldı (ramaznnyalcnn/brats-asama1-capraz)")
    except Exception as hata:  # Kaggle adımı tam eğitimi bekletmez.
        yaz("Kaggle F-A/F-B başlatılamadı:", hata)
    kod = subprocess.call([sys.executable, str(DIZIN / "gpu_pilotu.py"), "temel", "--tam", "--ayar-dosyasi", str(TAM_AYAR)])
    time.sleep(90)
    if kod or not etkin("brats-asama1-dinamik-tam"):
        yaz(f"tam eğitim başlatılamadı (çıkış {kod})")
        return 1
    yaz("tam eğitim başlatıldı · günlük", DIZIN / "sonuclar/asama1-v4/tam/dinamik-tam/canli.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
