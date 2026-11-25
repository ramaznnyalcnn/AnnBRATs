"""Linux'ta Aşama 1 defterini RAM/CPU kotasıyla çalıştırıp canlı eğitim günlüğünü saklar."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

# Tam koşudan sonraki ince ayar adımları. Her adım kendi dizinine yazar ve kesilirse kaldığı yerden sürer.
ADIMLAR = {
    # Aşırı uyumu azaltma: artırma + dropout + güçlü weight decay + kosinüs LR, ep16'dan başlar.
    "duzenli": dict(kosu="karisim-duzenli", baslangic=["karisim"], epoch=8, sabir=8, artirma=True,
                    dropout=0.1, wd=0.05, lr=1e-4, lr_son=1e-5, isinma=200, tohum_kaydir=100,
                    kalibrasyon=["karisim", "karisim-duzenli"]),
    # ET: Student-t kayıp + atlastan sapan bölgelere ek ağırlık; iki adaydan doğrulamada iyi olanla başlar.
    "et": dict(kosu="karisim-et", baslangic=["karisim", "karisim-duzenli"], epoch=4, sabir=4, artirma=True,
               dropout=0.1, wd=0.05, lr=5e-5, lr_son=5e-6, isinma=200, tohum_kaydir=200,
               kayip="student", nu=4, anomali_agirlik=3, kalibrasyon=["karisim-et"],
               karsilastir=["karisim", "karisim-duzenli", "karisim-et"]),
    # Dikkat katmanlarının katkısı: karisim'in ilk koşusuyla aynı ayar ve görünüm tohumları, sıfırdan eğitim.
    # En fazla 50 epoch; doğrulama NLL'i 5 epoch üst üste iyileşmezse durur ve en iyi epoch'un ağırlıkları kullanılır.
    "dikkatsiz": dict(yontem="dikkatsiz", kosu="dikkatsiz", epoch=50, sabir=5, ayni_epoch=["karisim", "dikkatsiz"]),
    # Final planı P1: kopyasız temel ağ + tümör olasılığına göre dinamik kayıp, 128 eğitim / 32 doğrulama hastası.
    # Sonuçlar sonuclar/asama1-v4/pilot/ altına yazılır; tam/ dosyalarına dokunulmaz.
    "dinamik": dict(yontem="temel", kosu="dinamik-p1", dizin="pilot", cekim=[128, 32], epoch=40, sabir=5,
                    artirma=True, dropout=0.1, wd=0.05, lr=3e-4, lr_son=3e-5, isinma=200,
                    dinamik=dict(tumor=4, et=4, isinma=[0, 0.5, 1])),
    # P1'in tam eğitimi: bütün eğitim çekimleri, β-NLL (Seitzer ve ark., 2022), dinamik terim katsayısı 3 ve
    # uzaysal artırma (ayna, ±10° döndürme, ±%10 ölçek, yavaş yoğunluk alanı, %25 yama düşürme).
    "dinamik-tam": dict(yontem="temel", kosu="dinamik-tam", epoch=40, sabir=5, artirma=True, artirma_v2=True,
                        beta=0.5, dropout=0.1, wd=0.05, lr=3e-4, lr_son=3e-5, isinma=200,
                        dinamik=dict(tumor=4, et=4, isinma=[0, 0.5, 1], katsayi=3)),
}
ZINCIR = ("duzenli", "et", "dikkatsiz")
KOTA = ["-p", "MemoryHigh=4G", "-p", "MemoryMax=5G", "-p", "MemorySwapMax=128M", "-p", "CPUQuota=65%"]


class CanliGunluk:
    def __init__(self, ekran, dosya):
        self.ekran = ekran
        self.dosya = dosya

    def write(self, metin):
        self.ekran.write(metin)
        self.dosya.write(metin)
        self.flush()
        return len(metin)

    def flush(self):
        self.ekran.flush()
        self.dosya.flush()


def adim_yontemi(adim):
    return ADIMLAR[adim].get("yontem", "karisim")


def zinciri_calistir(dizin, yontem):
    # Adımlar sırayla, ayrı süreçlerde çalışır; biri hata verirse zincir durur.
    tam = dizin / "sonuclar" / "asama1-v4" / "tam"
    with (tam / "zincir.log").open("a", encoding="utf-8") as gunluk:
        def yaz(metin):
            satir = f"{datetime.now().isoformat(timespec='seconds')} {metin}"
            print(satir, flush=True)
            gunluk.write(satir + "\n")
            gunluk.flush()

        yaz(f"Zincir başlangıcı · {' → '.join(ZINCIR)}")
        for adim in ZINCIR:
            if (tam / ADIMLAR[adim]["kosu"] / "adim-tamam.json").is_file():
                yaz(f"{adim}: daha önce tamamlanmış, atlandı")
                continue
            yaz(f"{adim}: başladı · günlük {tam / ADIMLAR[adim]['kosu'] / 'canli.log'}")
            kod = subprocess.call([sys.executable, "-u", str(Path(__file__).resolve()), adim_yontemi(adim), "--tam",
                                   "--asiri-uyum", "--adim", adim, "--kota-icinde"])
            if kod:
                yaz(f"{adim}: HATA (çıkış {kod}); zincir durdu")
                return kod
            yaz(f"{adim}: tamamlandı")
        yaz("Zincir tamamlandı")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yontem", nargs="?", default="temel",
                        choices=["temel", "karisim", "yerel", "birlikte", "dikkatsiz"])
    parser.add_argument("--kota-icinde", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--tam", action="store_true", help="Tam kohortu arka planda eğit ve mevcut kayıttan sürdür.")
    parser.add_argument("--asiri-uyum", action="store_true",
                        help="Tam koşudan sonra eğitim ve doğrulama hastalarında aşırı uyum testini çalıştır.")
    parser.add_argument("--adim", choices=sorted(ADIMLAR), help="Tam koşunun tek bir ince ayar adımı.")
    parser.add_argument("--ayar-dosyasi", type=Path,
                        help="ADIMLAR girdisi biçiminde bir JSON ayarı (hiperparametre denemeleri için).")
    parser.add_argument("--zincir", action="store_true",
                        help=f"İnce ayar adımlarını ({' → '.join(ZINCIR)}) arka planda sırayla çalıştır.")
    args = parser.parse_args()
    if args.ayar_dosyasi and args.adim:
        parser.error("--adim ile --ayar-dosyasi birlikte kullanılmaz.")
    if args.ayar_dosyasi:
        args.ayar_dosyasi = args.ayar_dosyasi.resolve()
        ADIMLAR[args.ayar_dosyasi.stem] = json.loads(args.ayar_dosyasi.read_text(encoding="utf-8"))
        args.adim = args.ayar_dosyasi.stem
    if args.adim and not args.tam:
        parser.error("--adim yalnız --tam ile kullanılır.")
    if args.zincir and (args.tam or args.adim):
        parser.error("--zincir tek başına kullanılır.")
    if args.zincir and args.yontem != "karisim":
        parser.error("Zincir karisim yöntemiyle başlatılır.")
    if args.adim and args.yontem != adim_yontemi(args.adim):
        parser.error(f"{args.adim} adımı {adim_yontemi(args.adim)} yöntemi için tanımlı.")
    dizin = Path(__file__).resolve().parent

    if not args.kota_icinde:
        if args.zincir:
            # Uzun koşu boyunca bilgisayarın uykuya veya boşta beklemeye geçmesi engellenir.
            komut = ["systemd-run", "--user", "--unit=brats-asama1-zincir", "--collect", "--property=Type=exec", *KOTA,
                     "systemd-inhibit", "--what=sleep:idle", "--who=brats-asama1", "--why=Aşama 1 ince ayar zinciri",
                     "nice", "-n", "10", sys.executable, "-u", str(Path(__file__).resolve()), args.yontem,
                     "--zincir", "--kota-icinde"]
            kod = subprocess.call(komut)
            if not kod:
                print("Zincir arka planda başladı. İzlemek için:\n"
                      f"  tail -f {dizin / 'sonuclar/asama1-v4/tam/zincir.log'}\n"
                      "  journalctl --user -fu brats-asama1-zincir")
            return kod
        birim = f"brats-asama1-{ADIMLAR[args.adim]['kosu']}" if args.adim else "brats-asama1-tam"
        tur = ([f"--unit={birim}", "--collect", "--property=Type=exec"] if args.tam else ["--scope"])
        # Uzun koşularda bilgisayarın uykuya geçmesi engellenir.
        uyku = ["systemd-inhibit", "--what=sleep:idle", "--who=brats-asama1", f"--why=Aşama 1 · {birim}"] if args.tam else []
        komut = ["systemd-run", "--user", *tur, *KOTA, *uyku, "nice", "-n", "10",
                 sys.executable, "-u", str(Path(__file__).resolve()), args.yontem, "--kota-icinde"]
        if args.tam:
            komut.append("--tam")
        if args.asiri_uyum:
            komut.append("--asiri-uyum")
        if args.ayar_dosyasi:
            komut += ["--ayar-dosyasi", str(args.ayar_dosyasi)]
        elif args.adim:
            komut += ["--adim", args.adim]
        return subprocess.call(komut)

    os.chdir(dizin)
    if args.zincir:
        return zinciri_calistir(dizin, args.yontem)
    kosu = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    rapor = dizin / "sonuclar" / "gpu-pilot" / kosu
    if args.tam:
        klasor = ADIMLAR[args.adim].get("dizin", "tam") if args.adim else "tam"
        rapor = dizin / "sonuclar" / "asama1-v4" / klasor / (ADIMLAR[args.adim]["kosu"] if args.adim else args.yontem)
    rapor.mkdir(parents=True, exist_ok=args.tam)
    os.environ.update(ASAMA1_PILOT_KOSUSU="" if args.tam else kosu, ASAMA1_TAM_EGITIM=str(int(args.tam)), ASAMA1_PILOT_YONTEMI=args.yontem,
                      ASAMA1_ASIRI_UYUM=str(int(args.asiri_uyum)),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      MPLBACKEND="Agg", MPLCONFIGDIR=str(rapor / ".matplotlib"))
    if args.adim:
        os.environ["ASAMA1_AYAR"] = json.dumps({k: v for k, v in ADIMLAR[args.adim].items() if k != "yontem"})
    defter = json.loads((dizin / "A-asama1.ipynb").read_text())
    ortam = {"__name__": "__main__"}
    with (rapor / "canli.log").open("a", encoding="utf-8") as dosya:
        with redirect_stdout(CanliGunluk(sys.stdout, dosya)), redirect_stderr(CanliGunluk(sys.stderr, dosya)):
            print("Tam eğitim başlangıcı" if args.tam else "Pilot başlangıcı", datetime.now().isoformat(), rapor,
                  *(["· adım", args.adim] if args.adim else []))
            try:
                for i, hucre in enumerate(defter["cells"]):
                    if hucre["cell_type"] == "code":
                        print("Hücre", i)
                        exec(compile("".join(hucre["source"]), f"A-asama1.ipynb#{i}", "exec"), ortam)
            except Exception:
                traceback.print_exc()
                return 1
            print("Tam eğitim tamamlandı" if args.tam else "Pilot tamamlandı", datetime.now().isoformat())
    if args.adim:
        (rapor / "adim-tamam.json").write_text(json.dumps(dict(adim=args.adim, bitis=datetime.now().isoformat(),
                                                               ayar=ADIMLAR[args.adim]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
