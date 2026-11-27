"""Aşama 1 → Aşama 2 çıktı paketi.

Her çekim için 14 eksik görünümün (1, 2 ya da 3 gizli sekans) bütün gizli hedeflerinde Aşama 1'in
bölgesel tahmini μ ve ham σ'sı, 32³ alt bölge ızgarasında (her hücre 4×4×4 voksel) kaydedilir.

Çapraz üretim:
  - eğitim çekimi → onu görmemiş yarının modeli (F-A'nın eğitim çekimleri F-B'den, F-B'ninkiler F-A'dan);
  - doğrulama ve test çekimi → F-A ve F-B ayrı ayrı. Birleştirmeyi Aşama 2 yükleyicisi yapar.
Açık sekanslar için gerçek bölgesel ortalama da aynı tanımla (Aşama 1'in bolge_ortalamalari) kaydedilir.

Kullanım (yerel GPU boşken):
  python asama2_paket.py --fa <F-A/en_iyi.pt> --fb <F-B/en_iyi.pt>
Sınama (bölüm başına birkaç çekim, ayrı klasöre, CPU'da da çalışır):
  python asama2_paket.py --fa ... --fb ... --deneme 1 --cihaz cpu
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

KOD = Path(__file__).resolve().parent
# Yalnız ayar, envanter, model ve çıkarım tanımları. Eğitim (27) ve sonraki ölçüm hücreleri çalışmaz.
TANIM_HUCRELERI = (2, 4, 5, 7, 9, 11, 13, 15)
BICIM = 1


def asama1_ortami(ara_dizin, cihaz="cuda", korumali=True):
    """Defterin tanım hücrelerini bir sözlükte çalıştırır ve o sözlüğü döndürür.

    cihaz="cpu" GPU'yu gizler. korumali=True tam eğitimin korumalarını açar (sıcaklık ve RAM beklemesi,
    GPU bellek payı %84); Aşama 2 eğitimi kendi GPU kullanımını yönettiği için False verir.
    """
    if cihaz == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(ASAMA1_TAM_EGITIM="1" if korumali and cihaz == "cuda" else "0", ASAMA1_PILOT_KOSUSU="",
                      ASAMA1_AYAR="{}", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      MPLBACKEND="Agg")
    os.chdir(KOD)
    hucreler = json.loads((KOD / "A-asama1.ipynb").read_text(encoding="utf-8"))["cells"]
    ortam = {"__name__": "asama2_paket"}
    gunluk = io.StringIO()
    try:
        with contextlib.redirect_stdout(gunluk):
            for i in TANIM_HUCRELERI:
                exec(compile("".join(hucreler[i]["source"]), f"A-asama1.ipynb#{i}", "exec"), ortam)
                if i == 2:
                    # Hücre 7 envanter ve görünüm tablolarını DENEY_DIZINI'ne yazar; Aşama 1 klasörlerine dokunmasın.
                    ortam["DENEY_DIZINI"] = Path(ara_dizin)
    except Exception:
        print(gunluk.getvalue(), file=sys.stderr)
        raise
    return ortam


def sha256(yol):
    imza = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            imza.update(parca)
    return imza.hexdigest()


def kaynak_atamasi(o, modeller):
    """Çekim → tahmin üretecek model adları. Sızıntı denetimleri burada; biri tutmazsa üretim başlamaz."""
    bolum, hasta = o["bolum"], o["hasta"]
    egitim = {c for c in o["cekimler"] if bolum[c] == "egitim"}
    gordu = {ad: set(ag.egitim_cekimleri) for ad, ag in modeller.items()}
    imza = o["veri_bolme_imzasi"]()
    for ad, ag in modeller.items():
        if ag.veri_bolme_ozeti != imza:
            raise ValueError(f"P1: {ad} başka bir veri bölmesiyle eğitilmiş.")
        if not gordu[ad] <= egitim:
            raise ValueError(f"P2: {ad} eğitim dışı çekim görmüş: {sorted(gordu[ad] - egitim)[:3]}")
    a, b = gordu["F-A"], gordu["F-B"]
    if a & b or {hasta[c] for c in a} & {hasta[c] for c in b}:
        raise ValueError("P3: iki yarı çekim ya da hasta paylaşıyor.")
    if a | b != egitim:
        raise ValueError(f"P4: {len(egitim - a - b)} eğitim çekimi hiçbir yarıda değil.")
    atama = {}
    for c in o["cekimler"]:
        if bolum[c] == "egitim":
            atama[c] = ("F-B",) if c in a else ("F-A",)
        else:
            atama[c] = ("F-A", "F-B")
    return atama


def cekim_paketi(o, c, modeller, adlar):
    """Bir çekimin bütün görünümlerindeki tahminleri tek sözlükte topla (CPU, float16)."""
    torch, SEK = o["torch"], o["SEKANSLAR"]
    izgaraya, bolge_ortalamalari, ESIK = o["izgaraya"], o["bolge_ortalamalari"], o["ESIK"]
    acik_ort, acik_gec = [], []
    for s in SEK:
        x, m = o["normalize_sekans"](c, s)
        deger, oran = bolge_ortalamalari(x, m)
        acik_ort.append(izgaraya(deger)[0, 0])
        acik_gec.append(izgaraya((oran > ESIK).float())[0, 0] > 0.5)
    tahminler = {}
    for ad in adlar:
        ag = modeller[ad]
        if c in ag.egitim_cekimleri:
            raise AssertionError(f"P5: {c} kendi eğitimini görmüş {ad} modelinden tahmin alıyor.")
        tahminler[ad] = {}
        for gizli in o["gorunumler"](c):
            acik = [s for s in SEK if s not in gizli]
            sonuc = o["cekim_tahmini"](ag, c, acik)
            if list(sonuc["hedefler"]) != list(gizli):
                raise AssertionError(f"Beklenmeyen hedef sırası: {c} {gizli}")
            k = o["ALT"] ** 3
            mu = torch.stack([sonuc["hedefler"][s]["tahmin"][:, :k] for s in gizli])
            sigma = torch.stack([sonuc["hedefler"][s]["tahmin"][:, k:] for s in gizli])
            gecerli = sonuc["hedefler"][gizli[0]]["gecerli"]
            tahminler[ad]["+".join(gizli)] = dict(
                mu=izgaraya(mu)[:, 0].half().cpu(), sigma=izgaraya(sigma)[:, 0].half().cpu(),
                gecerli=(izgaraya(gecerli[None].float())[0, 0] > 0.5).cpu())
    return dict(bicim=BICIM, cekim=c, hasta=o["hasta"][c], bolum=o["bolum"][c], sekanslar=list(SEK),
                acik_ortalama=torch.stack(acik_ort).half().cpu(), acik_gecerli=torch.stack(acik_gec).cpu(),
                kaynak=list(adlar), checkpoint={ad: modeller[ad].kayit_bilgisi["sha256"] for ad in adlar},
                tahminler=tahminler)


def atomik_kaydet(torch, veri, yol):
    with tempfile.NamedTemporaryFile(dir=yol.parent, delete=False) as f:
        gecici = Path(f.name)
    try:
        torch.save(veri, gecici)
        gecici.replace(yol)
    finally:
        gecici.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fa", type=Path, required=True, help="F-A en_iyi.pt")
    p.add_argument("--fb", type=Path, required=True, help="F-B en_iyi.pt")
    p.add_argument("--cikti", type=Path, default=KOD / "sonuclar" / "asama2-paket")
    p.add_argument("--cihaz", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deneme", type=int, default=0, help="Bölüm başına bu kadar çekim; çıktı ayrı klasöre")
    args = p.parse_args()
    fa, fb = args.fa.resolve(), args.fb.resolve()
    cikti = args.cikti.resolve()
    if args.deneme:
        cikti = cikti.with_name(cikti.name + "-deneme")
    (cikti / "cekimler").mkdir(parents=True, exist_ok=True)

    o = asama1_ortami(cikti / "asama1-ortami", args.cihaz)
    torch = o["torch"]
    torch.set_grad_enabled(False)
    modeller = {"F-A": o["secili_modeli_yukle"](fa), "F-B": o["secili_modeli_yukle"](fb)}
    atama = kaynak_atamasi(o, modeller)

    ust = dict(bicim=BICIM, sigma="ham", izgara=o["BOY"] * o["ALT"] // o["YAMA"], hucre_voksel=o["YAMA"] // o["ALT"],
               sekanslar=list(o["SEKANSLAR"]), gorunumler=["+".join(g) for g in o["tum_maskeler"]],
               geometri_id=o["geometri_id"], veri_bolme_ozeti=o["veri_bolme_imzasi"](),
               checkpoint={ad: dict(yol=str(y), **ag.kayit_bilgisi) for (ad, ag), y in zip(modeller.items(), (fa, fb))},
               egitim_yarisi={ad: len(ag.egitim_cekimleri) for ad, ag in modeller.items()},
               # Yükleyicinin sızıntı testi (eğitim çekimi karşı yarıdan mı) bu listelerle yapılır.
               egitim_cekimleri={ad: sorted(ag.egitim_cekimleri) for ad, ag in modeller.items()})
    manifest = cikti / "manifest.json"
    if manifest.is_file():
        eski = json.loads(manifest.read_text(encoding="utf-8"))
        if {k: v for k, v in eski.items() if k != "cekimler"} != json.loads(json.dumps(ust)):
            raise ValueError(f"{manifest} başka checkpoint ya da ayarla üretilmiş; karışık paket oluşmasın.")
    manifest.write_text(json.dumps(ust, ensure_ascii=False, indent=1), encoding="utf-8")

    sira = sorted(atama, key=lambda c: (("egitim", "dogrulama", "test").index(o["bolum"][c]), c))
    if args.deneme:
        sira = [c for b in ("egitim", "dogrulama", "test") for c in [c for c in sira if o["bolum"][c] == b][:args.deneme]]
    bas, yapilan = time.monotonic(), 0
    for i, c in enumerate(sira, 1):
        yol = cikti / "cekimler" / f"{c}.pt"
        if not yol.is_file():
            o["kaynak_kontrolu"]()
            atomik_kaydet(torch, cekim_paketi(o, c, modeller, atama[c]), yol)
            yapilan += 1
        if i % 25 == 0 or i == len(sira):
            gecen = time.monotonic() - bas
            kalan = gecen / max(yapilan, 1) * (len(sira) - i)
            print(f"{i}/{len(sira)} · {gecen / 60:.1f} dk · kalan ~{kalan / 60:.0f} dk", flush=True)

    # Tamamlanınca çekim listesi manifeste eklenir; yükleyici eksik paketi buradan anlar.
    ust["cekimler"] = {c: dict(bolum=o["bolum"][c], hasta=o["hasta"][c], kaynak=list(atama[c])) for c in sira}
    manifest.write_text(json.dumps(ust, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Paket tamam:", cikti, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
