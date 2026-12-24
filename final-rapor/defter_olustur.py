"""Final defterini (codebase/AnnBRATs-final.ipynb) üretir. Çalıştırmak için:
    python final-rapor/defter_olustur.py
Sonra defter codebase/ klasöründen çalıştırılır (bkz. defterin "Nasıl çalıştırılır" bölümü).
"""
from pathlib import Path

import nbformat as nbf

DEPO = Path(__file__).resolve().parents[1]
hucreler = []


def md(metin):
    hucreler.append(nbf.v4.new_markdown_cell(metin.strip("\n")))


def kod(metin):
    hucreler.append(nbf.v4.new_code_cell(metin.strip("\n")))


# =============================================================================================== giriş
md(r"""
# Eksik MR Sekanslarıyla Beyin Tümörü Segmentasyonu — Final Defteri

**Yapay Sinir Ağları dönem projesi · BraTS 2023 GLI · Aralık 2026**

Klinik MR çekimlerinde dört standart sekansın (T1, kontrastlı T1 = T1c, T2, FLAIR) biri ya da birkaçı sıklıkla
eksiktir. Bu projede sekansların **herhangi bir alt kümesiyle** çalışan bir tümör segmentasyon modeli geliştirdik ve
15 açık sekans kombinasyonunun hepsinde ölçtük.

| Aşama | Ne yaptık | Sonuç |
|---|---|---|
| 1 | Açık sekanslardan gizli sekansın bölgesel yoğunluğunu (μ) ve belirsizliğini (σ) tahmin eden Transformer | Tahmin başarılı, iyi kalibre |
| 2 | μ ve σ'yı 3B U-Net'e ek kanal olarak vermek (B, B-mu, B-mu-sigma) | Katkı yok: −3,6 puan |
| 3 | Sekans başına uzman (U1–U4) ve onları genel modelle birleştiren hibrit (**U-Hibrit-B**) | **Kilitli testte 80,2 Dice (+2,9)** |
| Ek | Eksik sekansın uzman özelliklerini eldekilerden attention ile tahmin (bilgi matrisi) | Tahmin edilebilir (R² ≈ 0,7), ama segmentasyona katkısı yok |

Bu defter bütün sonuçları kayıtlı ölçüm tablolarından yeniden üretir ve son bölümde final modeli yükleyip örnek
hastalarda segmentasyon gösterir. Ayrıntılı anlatım: `final-rapor/AnnBRATs-final-raporu.docx`.

**İçindekiler**
1. Kurulum
2. Veri ve deney düzeni
3. Aşama 1: sekanslar arası tahmin
4. Aşama 2: tahmin segmentasyona katkı sağlıyor mu?
5. Aşama 3a: sekans uzmanları
6. Aşama 3b: hibrit model ve parametre sayıları
7. Eğitim eğrileri
8. Doğrulama: 15 kombinasyon
9. Kilitli test
10. Ek deney: bir sekanstan diğerleri hakkında ne bilinebilir?
11. Literatürle karşılaştırma
12. Final modelle çıkarım: örnek segmentasyonlar
13. Sonuç
""")

md(r"""
## Nasıl çalıştırılır?

Defteri `codebase/` klasöründen açın. Bölüm 1–11 yalnız depodaki ölçüm tablolarını okur; GPU ya da veri gerektirmez.
Bölüm 12 (çıkarım) için ayrıca şunlar gerekir; yoksa o bölüm atlanır:

| Ne | Nereden | Ortam değişkeni (varsayılan) |
|---|---|---|
| Ağırlıklar | GitHub Releases `agirliklar-v1` (yerleri `docs/TEST.md`'de) | `ANNBRATS_AGIRLIK` (`codebase/sonuclar`) |
| Aşama 2 paketi | Kaggle veri seti `brats-asama2-paket` | `ANNBRATS_PAKET` (`codebase/veri/asama2-paket`) |
| Önbellek (128³ hacimler) | Kaggle veri seti `brats-asama1-onbellek` | `ASAMA1_ONBELLEK` (`codebase/veri/onbellek`) |

Gereken paketler: `torch`, `numpy`, `pandas`, `matplotlib` (ayrıca `codebase/KURULUM.md`).
""")

# =============================================================================================== 1. kurulum
md("## 1. Kurulum")
kod(r'''
import csv
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, Markdown, display

KOD = Path.cwd()
assert (KOD / "asama2_veri.py").exists(), "Defteri codebase/ klasöründen çalıştırın."
sys.path.insert(0, str(KOD))
warnings.filterwarnings("ignore")

SONUC = KOD / "sonuclar"
RAPOR = KOD.parent / "final-rapor"
AGIRLIK = Path(os.getenv("ANNBRATS_AGIRLIK", SONUC))
PAKET = Path(os.getenv("ANNBRATS_PAKET", KOD / "veri" / "asama2-paket"))
os.environ.setdefault("ASAMA1_ONBELLEK", str(KOD / "veri" / "onbellek"))
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEK = ["t1n", "t1c", "t2w", "t2f"]
SEK_AD = {"t1n": "T1", "t1c": "T1c", "t2w": "T2", "t2f": "FLAIR"}
KOMBINASYONLAR = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
                  "1110", "1101", "1011", "0111", "1111"]  # T1 T1c T2 FLAIR sırasıyla açık (1) / gizli (0)
GRUPLAR = [("gizli3", "1 sekans"), ("gizli2", "2 sekans"), ("gizli1", "3 sekans"), ("gizli0", "4 sekans"),
           ("hepsi", "15 kombinasyon")]


def acik_ad(k):
    return " + ".join(SEK_AD[s] for s, b in zip(SEK, k) if b == "1")


def json_oku(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def temiz(ad):
    """'U-Hibrit-B@e70' → 'U-Hibrit-B'; 'yonlendirme[U-Hibrit-B@e70]' → 'Yönlendirme'."""
    if ad.startswith("yonlendirme["):
        return "Yönlendirme" + ("" if "U-Hibrit-B" in ad else " (U-Hibrit)")
    return {"uzman": "Uzman"}.get(ad, ad.split("@")[0])


# Görsel düzen: nötr gri taban, mavi ana model.
RENK = {"B-devam": "#9b9a95", "U-Hibrit": "#eb6834", "U-Hibrit-B": "#2a78d6", "Yönlendirme": "#1baf7a",
        "Uzman": "#1baf7a"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "axes.axisbelow": True, "legend.frameon": False, "font.size": 9})

AGIRLIK_YOLLARI = {
    "B-devam": AGIRLIK / "asama2/B-devam/en_iyi.pt",
    **{f"U{i}": AGIRLIK / f"asama3/U{i}-tam/en_iyi.pt" for i in (1, 2, 3, 4)},
    "U-Hibrit-B": AGIRLIK / "asama3/U-Hibrit-B/en_iyi.pt",
}
agirlik_var = all(p.exists() for p in AGIRLIK_YOLLARI.values())
veri_var = (PAKET / "manifest.json").exists() and Path(os.environ["ASAMA1_ONBELLEK"]).exists()
print(f"PyTorch {torch.__version__} · cihaz {CIHAZ}"
      + (f" ({torch.cuda.get_device_name(0)})" if CIHAZ.type == "cuda" else ""))
print(f"Ağırlıklar: {'var' if agirlik_var else 'YOK (bölüm 12 atlanır)'} · Veri: {'var' if veri_var else 'YOK (bölüm 12 atlanır)'}")
''')

# =============================================================================================== 2. veri
md(r"""
## 2. Veri ve deney düzeni

- **Veri:** BraTS 2023 Adult Glioma eğitim paketi, 1 251 çekim / 1 133 hasta. Etiketler: 1 nekroz, 2 ödem, 3 kontrast
  tutan tümör. Değerlendirilen bölgeler: WT = {1, 2, 3}, TC = {1, 3}, ET = {3}.
- **Bölme:** hasta düzeyinde (aynı hastanın bütün çekimleri aynı grupta), tohum 42. Test bölmesi model seçimi bitene
  kadar hiç açılmadı ve en sonda **bir kez** ölçüldü.
- **Önişleme:** her sekans kendi beyin içinde z-puanı; 243 mm'lik ortak küp 128³'e örneklendi (~1,9 mm voksel).
- **Gizleme:** eğitimde gizli sekans sayısı k = 0/1/2/3 için %10/%30/%30/%30. Gizli sekansın görüntüsü sıfır, ayrı bir
  erişim kanalı hangi sekansın eksik olduğunu söyler.
- **Değerlendirme:** her çekim 15 açık sekans kombinasyonunun her birinde; test zamanı artırma (3 eksende ayna, 8
  birleşim = TTA-8); Dice önce çekim, sonra hasta başına ortalanır; farklar hasta düzeyinde eşleştirilmiş önyüklemeyle
  (%95 GA).
""")
kod(r'''
bolme = pd.read_csv(SONUC / "asama1-v4/tam/bolme-ozeti.csv")
bolme = bolme.rename(columns={"bolum": "Bölüm", "hasta": "Hasta", "cekim": "Çekim", "denetlenen_ET_hasta": "ET içeren hasta"})
display(bolme[["Bölüm", "Hasta", "Çekim", "ET içeren hasta"]].set_index("Bölüm"))
''')

# =============================================================================================== 3. aşama 1
md(r"""
## 3. Aşama 1: sekanslar arası tahmin

Bir hedef sekans saklanır; Transformer diğer açık sekanslardan bu sekansın her 4³ alt bölgesi için ortalama
yoğunluğunu (μ) ve belirsizliğini (σ) tahmin eder (uzman etiketi gerekmez). Model, kodu ve 28 (hedef, açık küme)
koşulunun ölçümü `codebase/A-asama1.ipynb` defterindedir. Burada yalnız sonuçlar okunur.

Referanslar: **sıfır** (gizli sekans = beyin ortalaması), **kopya** (en benzer açık sekansı kopyala), **atlas**
(eğitim hastalarında konum başına ortalama).
""")
kod(r'''
k28 = pd.read_csv(SONUC / "asama1-v4/tam/dinamik-tam/Asama1-28-kosul.csv")
ozet1 = k28.groupby("bolge").apply(lambda d: pd.Series({
    "MAE (model)": d.mae.mean(), "MAE (atlas)": d.mae_atlas.mean(), "MAE (kopya)": d.mae_kopya.mean(),
    "atlası geçen koşul": f"{(d.mae < d.mae_atlas).sum()}/28", "kopyayı geçen koşul": f"{(d.mae < d.mae_kopya).sum()}/28",
    "kapsama90 (nominal %90)": f"%{100 * d.kapsama90.mean():.1f}"}))
display(Markdown("**28 koşulun ortalaması** (MAE z biriminde, düşük daha iyi):"))
display(ozet1.loc[["Beyin", "ET", "ET_disi"]].round(3))

birincil = k28[(k28.hedef == "T1c") & (k28.acik == "T1+T2+FLAIR") & k28.bolge.isin(["Beyin", "ET"])]
display(Markdown("**Birincil koşul: T1c gizli, T1 + T2 + FLAIR açık**"))
display(birincil[["bolge", "mae", "mae_sifir", "mae_kopya", "mae_atlas", "kapsama90"]].set_index("bolge").round(3))
display(Image(SONUC / "asama1-v4/tam/dinamik-tam/Asama1-kapsama-genislik.png", width=700))
''')
md(r"""
**Yorum:** tahmin görevi kendi ölçütleriyle başarılı: model 28 koşulun hepsinde atlası geçiyor ve normal dokuda
belirsizlik iyi kalibre (kapsama ≈ %90). Ama ET'de kapsama %74'te kalıyor: kontrast tutan halkanın parlaklığı diğer
sekanslarda fiziksel olarak yok, model bunu ortalamaya doğru büzüyor.
""")

# =============================================================================================== 4. aşama 2
md(r"""
## 4. Aşama 2: tahmin segmentasyona katkı sağlıyor mu?

Üç model, yalnız giriş kanalları farklı olacak biçimde eğitildi (düz 3B U-Net, 12,7 M parametre, nnU-Net tarifi):
**B** (görüntüler + erişim), **B-mu** (+ μ), **B-mu-sigma** (+ μ + σ). Karşılaştırma kuralları eğitimden önce yazıldı;
birincil sonuç 15 kombinasyon ortalaması, Holm düzeltmeli.
""")
kod(r'''
k2 = pd.read_csv(SONUC / "asama2/degerlendirme/karsilastirma-dogrulama.csv")
ort = {}
for _, r in k2.iterrows():
    for m, v in ((r.model1, r.ort1), (r.model2, r.ort2)):
        ort[(r.grup, r.olcu, m)] = v * 100
satirlar = []
for m in ("B", "B-mu", "B-mu-sigma"):
    s = {"Model": m}
    s.update({o.upper(): ort[("hepsi", o, m)] for o in ("wt", "tc", "et", "ort")})
    s.update({f"{g[-1]} gizli": ort[(g, "ort", m)] for g in ("gizli=0", "gizli=1", "gizli=2", "gizli=3")})
    satirlar.append(s)
display(Markdown("**Dice (%), 15 kombinasyon, TTA-8, eşikli:**"))
display(pd.DataFrame(satirlar).set_index("Model").round(1))

fark = k2[(k2.grup == "hepsi") & (k2.olcu == "ort")].copy()
fark["fark [%95 GA]"] = [f"{100*a:+.1f} [{100*b:+.1f}; {100*c:+.1f}]" for a, b, c in zip(fark.fark, fark.alt95, fark.ust95)]
display(fark[["model1", "model2", "fark [%95 GA]", "p_holm"]].rename(columns={"p_holm": "p (Holm)"}).set_index("model1"))

abl = pd.read_csv(SONUC / "asama2/degerlendirme/ablasyon-ozet.csv")
abl = abl[abl.olcu == "ort"].assign(**{"fark (puan)": lambda d: (100 * d.fark).round(1)})
display(Markdown("**Ablasyonlar** (kâhin: gizli μ yerine gerçek bölgesel ortalama; σ = 0):"))
display(abl[["model", "kosul", "fark (puan)"]].set_index("model"))
for d in json_oku(SONUC / "asama2/degerlendirme/doz-ozet.json"):
    print(f"Doz–yanıt, {d['model']}: ρ(Aşama 1 hatası, Dice kazancı) = {d['rho']:+.3f} [{d['alt95']:+.3f}; {d['ust95']:+.3f}]")
''')
md(r"""
**Yorum:** μ kanalları segmentasyonu iyileştirmedi, kötüleştirdi (−3,6 puan). Kâhin ablasyonu, Aşama 1 kusursuz
olsaydı bile μ'nün B'yi geçemeyeceğini gösteriyor; doz–yanıt korelasyonu sıfır. Bu yüzden Aşama 1 bırakıldı ve B,
daha düşük öğrenme oranıyla sürdürüldü (**B-devam**, Aşama 3'ün tabanı).
""")

# =============================================================================================== 5. uzmanlar
md(r"""
## 5. Aşama 3a: sekans uzmanları

Her sekans için B-devam'dan başlayan ve yalnız o sekans açıkken eğitilen bir uzman (U1 = T1, U2 = T2, U3 = FLAIR,
U4 = T1c; en fazla 40 epoch). Ölçüm: yalnız o sekans verildiğinde, TTA-8, 170 hasta.
""")
kod(r'''
satirlar = []
for s in ("t1n", "t2w", "t2f", "t1c"):
    o = json_oku(SONUC / f"asama3/olcum-{s}/ozet-{s}.json")
    b = next(v for k, v in o.items() if k.startswith("B-devam"))
    uad, u = next((k, v) for k, v in o.items() if k.startswith("U"))
    f = u["fark_ort"]
    satirlar.append({"Girdi": f"Yalnız {SEK_AD[s]}", "B-devam": 100 * b["ort"], "Uzman": 100 * u["ort"],
                     "fark [%95 GA]": f"{100*f['fark']:+.1f} [{100*f['ga'][0]:+.1f}; {100*f['ga'][1]:+.1f}]",
                     "Uzman WT/TC/ET": f"{100*u['wt']:.1f} / {100*u['tc']:.1f} / {100*u['et']:.1f}",
                     "epoch": uad.split("@")[1]})
uzman_tablo = pd.DataFrame(satirlar).set_index("Girdi")
display(uzman_tablo.round(1))

fig, ax = plt.subplots(figsize=(6.5, 2.6))
x = np.arange(4)
ax.bar(x - 0.2, uzman_tablo["B-devam"], 0.38, color=RENK["B-devam"], label="B-devam (genel)")
ax.bar(x + 0.2, uzman_tablo["Uzman"], 0.38, color=RENK["Uzman"], label="Uzman")
ax.set_xticks(x, uzman_tablo.index); ax.set_ylim(50, 88); ax.set_ylabel("Dice ort. (%)"); ax.legend(loc="upper left")
plt.show()
''')
md("**Yorum:** dört uzman da genel modeli tek sekans durumunda 3–5 puan geçiyor (hepsinde p < 0,0001).")

# =============================================================================================== 6. hibrit
md(r"""
## 6. Aşama 3b: hibrit model ve parametre sayıları

**U-Hibrit-B:** her sekans kendi uzmanının kodlayıcısından geçer; B-devam'ın kodlayıcısı eldeki bütün sekanslarla
beşinci kol olarak katılır. Beş seviyenin her birinde maskeli ortalama F = (Σ aₘFₘ + F_B) / (Σ aₘ + 1), ardından erişim
kapısı; darboğazda sekanslar arası dikkat; çıkışta B-devam'ın çözücüsü. **U-Hibrit** aynı yapının B kolsuz hâlidir.

Kayıp: derin gözetimli Dice + BCE + 1,0 · yardımcı kayıp (her örnekte eldeki sekanslardan biri tek başına) + 0,2 ·
Tversky (ET) + 0,2 · 4 sekanslı tahminden öz-damıtma. Kod: `asama3_hibrit.py`.
""")
kod(r'''
display(Image(RAPOR / "sekil-hibrit-mimari.png", width=760))

import asama2_veri as V
from asama2_model import UNet3B
from asama3_hibrit import UHibrit


def psay(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def iskelet():
    return UNet3B(V.KANAL["B"], 24, 5)


satirlar = [{"Model": "B / B-devam / her uzman (3B U-Net)", "Toplam (M)": psay(iskelet()),
             "Kodlayıcılar (M)": psay(iskelet().kodlayici), "Çözücü (M)": psay(iskelet()) - psay(iskelet().kodlayici),
             "Füzyon (M)": 0.0}]
for genel in (False, True):
    h = UHibrit([iskelet() for _ in range(4)], iskelet(), genel)
    kodl = psay(h.kodlayicilar) + (psay(h.genel_kod) if h.genel_kod is not None else 0)
    satirlar.append({"Model": "U-Hibrit-B (final)" if genel else "U-Hibrit", "Toplam (M)": psay(h),
                     "Kodlayıcılar (M)": kodl, "Çözücü (M)": psay(h.cozucu) + psay(h.yukari) + psay(h.basliklar),
                     "Füzyon (M)": psay(h.kapilar) + psay(h.iliski)})
display(pd.DataFrame(satirlar).set_index("Model").round(2))
''')
md(r"""
Parametrelerin %88'i kodlayıcılarda; füzyon katmanları yalnız ~%1. Hibritin gücü yeni büyük bir katmandan değil,
uzmanlardan devralınan kodlayıcılardan geliyor. Sınır: final model genel modelin ~3,5 katı; kazancın ne kadarının
yöntemden, ne kadarının ek kapasiteden geldiği ayrıştırılmadı.
""")

# =============================================================================================== 7. eğitim eğrileri
md("## 7. Eğitim eğrileri\n\nDoğrulama Dice'ı (çekim başına sabit bir gizleme, TTA'sız), eğitim sırasında her epoch sonunda.")
kod(r'''
def egri(yol):
    d = pd.read_csv(yol)
    return d.epoch.values, d.dog_ort.values * 100


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2))
for ad, yol in (("U-Hibrit-B", "asama3/U-Hibrit-B"), ("U-Hibrit", "asama3/U-Hibrit"), ("B-devam", "asama2/B-devam")):
    e, v = egri(SONUC / yol / "epochlar.csv")
    a1.plot(e, v, color=RENK[ad], lw=1.5, label=f"{ad} (en iyi e{e[v.argmax()]}: {v.max():.1f})")
a1.set_xlabel("Epoch"); a1.set_ylabel("Doğrulama Dice ort. (%)"); a1.set_ylim(72, 80); a1.legend(loc="lower right")
a1.set_title("Genel model ve hibritler", fontsize=9)
for i, (u, ad) in enumerate((("U1", "T1"), ("U2", "T2"), ("U3", "FLAIR"), ("U4", "T1c"))):
    e, v = egri(SONUC / f"asama3/{u}-tam/epochlar.csv")
    a2.plot(e, v, lw=1.4, color=["#6250d6", "#eb6834", "#1baf7a", "#2a78d6"][i], label=f"{u} ({ad})")
a2.set_xlabel("Epoch"); a2.set_title("Uzmanlar (yalnız kendi sekansı açık)", fontsize=9); a2.legend(loc="lower right")
plt.tight_layout(); plt.show()
''')
md(r"""
U-Hibrit-B 70. epoch'ta zirve yaptı; 80–100 arası öğrenme oranı sıfıra inerken düz kaldı. U1 23. epoch'ta zirve yapıp
aşırı uyuma girdi; U2 ve U3 40 epoch sınırına kadar hâlâ iyileşiyordu.
""")

# =============================================================================================== 8. doğrulama
md("## 8. Doğrulama: 15 kombinasyon (185 çekim, 170 hasta, TTA-8)")
kod(r'''
dog = {}
for klasor in ("olcum15-U-Hibrit", "olcum15-U-Hibrit-B"):
    for ad, v in json_oku(SONUC / f"asama3/{klasor}/ozet15.json").items():
        dog.setdefault(temiz(ad), v)
MODELLER = ["B-devam", "U-Hibrit", "U-Hibrit-B", "Yönlendirme"]


def grup_tablosu(o, onek=""):
    tablo = {ad: [100 * o[m][g][onek + "ort"] for g, _ in GRUPLAR] for m, ad in zip(MODELLER, MODELLER) if m in o}
    df = pd.DataFrame(tablo, index=[a for _, a in GRUPLAR])
    hb = o["U-Hibrit-B"]["hepsi"][f"fark_{onek}ort"]
    return df, hb


df, f = grup_tablosu(dog)
display(df.round(1))
print(f"U-Hibrit-B − B-devam (15 kombinasyon): {100*f['fark']:+.1f} [{100*f['ga'][0]:+.1f}; {100*f['ga'][1]:+.1f}] puan")
bolge = pd.DataFrame({m: [100 * dog[m]["hepsi"][k] for k in ("wt", "tc", "et")] for m in MODELLER}, index=["WT", "TC", "ET"])
display(Markdown("**Bölgelere göre (15 kombinasyon ortalaması):**")); display(bolge.round(1))
''')
kod(r'''
komb = pd.DataFrame({m: [100 * dog[m]["acik" + k]["ort"] for k in KOMBINASYONLAR] for m in ("B-devam", "U-Hibrit", "U-Hibrit-B")},
                    index=[acik_ad(k) for k in KOMBINASYONLAR])
komb["fark (U-Hibrit-B − B-devam)"] = komb["U-Hibrit-B"] - komb["B-devam"]
display(Markdown("**Kombinasyon başına (Dice ort., %):**")); display(komb.round(1))
print(f"U-Hibrit-B, B-devam'dan yüksek olduğu kombinasyon sayısı: {(komb.iloc[:, -1] > 0).sum()}/15")
''')

# =============================================================================================== 9. kilitli test
md(r"""
## 9. Kilitli test (188 çekim, 170 hasta, bir kez)

Seçilmiş modeller (B-devam e110, U-Hibrit e26, U-Hibrit-B e70, uzmanlar) test bölmesinde bir kez ölçüldü. Protokol
doğrulamayla aynı; Dice ayrıca tahmin özgün 240 × 240 × 155 ızgaraya geri örneklenerek hesaplandı (`y_` sütunları).
""")
kod(r'''
test = {temiz(ad): v for ad, v in json_oku(SONUC / "asama3/test15/ozet15.json").items()}
df_t, f_t = grup_tablosu(test, "y_")
df_v, _ = grup_tablosu(dog)
tablo = pd.concat({"Test (özgün ızgara)": df_t, "Doğrulama": df_v}, axis=1)
display(tablo.round(1))
print(f"Testte U-Hibrit-B − B-devam: {100*f_t['fark']:+.1f} [{100*f_t['ga'][0]:+.1f}; {100*f_t['ga'][1]:+.1f}] puan "
      f"(doğrulamada {100*f['fark']:+.1f})")
print("128³ ızgara ile özgün ızgara farkı (U-Hibrit-B, 15 komb.):",
      f"{100*(test['U-Hibrit-B']['hepsi']['ort'] - test['U-Hibrit-B']['hepsi']['y_ort']):+.2f} puan")

kazanc_t = [100 * (test["U-Hibrit-B"]["acik" + k]["y_ort"] - test["B-devam"]["acik" + k]["y_ort"]) for k in KOMBINASYONLAR]
kazanc_v = [100 * (dog["U-Hibrit-B"]["acik" + k]["ort"] - dog["B-devam"]["acik" + k]["ort"]) for k in KOMBINASYONLAR]
fig, ax = plt.subplots(figsize=(11, 3.2))
x = np.arange(15)
ax.bar(x - 0.2, kazanc_v, 0.38, color="#9fc3ee", label="Doğrulama")
ax.bar(x + 0.2, kazanc_t, 0.38, color=RENK["U-Hibrit-B"], label="Kilitli test")
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(x, [acik_ad(k).replace(" + ", "+") for k in KOMBINASYONLAR], rotation=40, ha="right", fontsize=7.5)
ax.set_ylabel("U-Hibrit-B − B-devam (puan)"); ax.legend(loc="upper right")
ax.set_title("Kombinasyon başına kazanç: doğrulama ve test", fontsize=9)
plt.tight_layout(); plt.show()
print(f"Testte U-Hibrit-B'nin önde olduğu kombinasyon: {sum(k > 0 for k in kazanc_t)}/15")
''')
md(r"""
**Yorum:** kazanç testte de aynı büyüklükte (+2,9 [+2,5; +3,3]; doğrulamada +2,7) ve 15 kombinasyonun hepsinde. Yani
doğrulamadaki seçimler teste belirgin bir iyimserlik taşımadı. Özgün ızgarada Dice, 128³'tekiyle aynı. Testte tek
sekansta uzman ile hibrit eşit olduğundan yönlendirme kuralı bir şey eklemiyor: **final model tek başına U-Hibrit-B.**
""")

# =============================================================================================== 10. bilgi matrisi
md(r"""
## 10. Ek deney: bir sekanstan diğerleri hakkında ne bilinebilir?

U-Hibrit-B donuk. Eksik sekansın uzman özellikleri (16³ ve 8³ seviyeler), eldeki sekans(lar)dan attention'lı bir
"tamamlayıcı" ile tahmin edildi; 28 (eldeki küme, hedef) çiftinin hepsi. R², hastaya bakmayan konum atlasına göre.
Referans: yalnız aynı konuma bakan doğrusal model. Dice sondası: tahmin edilen özellik dondurulmuş hibrite eksik
sekansın yerine verildi. Kod: `asama3_bilgi_matrisi.py`.
""")
kod(r'''
r2 = pd.read_csv(SONUC / "asama3/bilgi-matrisi/r2-ozet.csv")
ozet_r2 = r2.groupby(["seviye", "bolge"])[["r2_tam", "r2_yerel"]].mean().unstack(0).round(3)
ozet_r2.columns = [f"{'attention' if a == 'r2_tam' else 'yerel'} · {s}" for a, s in ozet_r2.columns]
display(Markdown("**R², 28 çiftin ortalaması** (seviye 3 = 16³, seviye 4 = 8³):"))
display(ozet_r2.loc[["beyin", "WT", "ET", "saglam"]].rename(columns=lambda c: c.replace("· 3", "· 16³").replace("· 4", "· 8³")))

et = r2[(r2.seviye == 3) & (r2.bolge == "ET")].pivot(index="hedef", columns="S", values="r2_tam")
sira = sorted(et.columns, key=lambda s: (s.count("+"), [["T1", "T1c", "T2", "FLAIR"].index(p) for p in s.split("+")]))
et = et.loc[["T1", "T1c", "T2", "FLAIR"], sira]
fig, ax = plt.subplots(figsize=(11, 2.8))
im = ax.imshow(et.values, cmap="Blues", vmin=0.6, vmax=0.8, aspect="auto")
for i in range(et.shape[0]):
    for j in range(et.shape[1]):
        if not np.isnan(et.values[i, j]):
            ax.text(j, i, f"{et.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if et.values[i, j] > 0.7 else "black")
ax.set_xticks(range(len(sira)), [s.replace("+", "+\n") for s in sira], fontsize=7)
ax.set_yticks(range(4), [f"→ {h}" for h in et.index]); ax.grid(False)
ax.set_xlabel("Eldeki sekanslar"); ax.set_title("Hedef sekansın ET bölgesindeki özelliklerinin R²'si (16³, attention)", fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.02); plt.tight_layout(); plt.show()

z = pd.read_csv(SONUC / "asama3/bilgi-matrisi/zar-cekim.csv")
hasta = z.groupby(["k", "hasta"])[["yalniz_S", "S_arti_tahmin", "S_arti_gercek_s34"]].mean().groupby("k").mean() * 100
hasta.loc["hepsi"] = z.groupby("hasta")[["yalniz_S", "S_arti_tahmin", "S_arti_gercek_s34"]].mean().mean() * 100
hasta.index = [f"{k} sekans eldeyken" if k != "hepsi" else "28 çiftin hepsi" for k in hasta.index]
hasta.columns = ["Yalnız eldekiler", "+ tahmin edilen özellik", "+ gerçek özellik (tavan)"]
display(Markdown("**Dice sondası (%, TTA'sız):**")); display(hasta.round(1))
''')
md(r"""
**Yorum:** eksik sekansın özelliklerinin tümörde ~%70'i eldekilerden tahmin edilebiliyor ve attention, aynı konuma
bakan doğrusal modelden yalnız ~0,01 iyi. Ama tahmini modele vermek Dice'ı değiştirmiyor; gerçek özellik +0,8 puan
veriyor. Tahmin edilebilen kısım modelin zaten bildiği bilgi; değer katan, tahmin edilemeyen ve sekansa özgü kısım. Bu,
Aşama 1'in sonucunu öğrenilmiş özellik düzeyinde doğruluyor.
""")

# =============================================================================================== 11. literatür
md(r"""
## 11. Literatürle karşılaştırma (BraTS 2023 GLI, 15 kombinasyon ortalaması)

Kaba bir yer tespitidir: makaleler 1 mm çözünürlükte, kendi test bölmelerinde ve 10–20 kat hesapla çalışıyor; aynı
yöntemin skoru makaleden makaleye 5–15 puan oynuyor. Ayrıntı: `docs/literatur-karsilastirma.md`.
""")
kod(r'''
lit = pd.DataFrame([
    ("UniME (2026)", 90.4, 84.5, 75.6, "test, 96³ kırpma, 1 mm"),
    ("IM-Fuse (2025)", 90.2, 85.5, 74.3, "test, 1 mm, 1000 epoch"),
    ("LASSNet (2026)", 90.5, 85.5, 73.6, "test, 1 mm, 1680 epoch"),
    ("M3AE (UniME tablosu)", 89.0, 83.0, 73.2, "test, 1 mm"),
    ("PMTM (2026)", 87.7, 82.7, 71.0, "test, 1 mm, 200 epoch"),
    ("RFNet (UniME tablosu)", 87.6, 79.2, 66.9, "test, 1 mm"),
    ("mmFormer (UniME tablosu)", 87.5, 78.5, 66.1, "test, 1 mm"),
    ("U-HVED (UniME tablosu)", 83.8, 71.4, 58.4, "test, 1 mm"),
    ("Zhou ve ark. 2020 (referans)", 59.7, 48.3, 37.6, "BraTS 2018"),
], columns=["Yöntem", "WT", "TC", "ET", "Not"])
biz = [(f"Bizim {m} (kilitli test)", *[100 * test[m]["hepsi"]["y_" + k] for k in ("wt", "tc", "et")], "test, 1,9 mm model, özgün ızgara")
       for m in ("U-Hibrit-B", "B-devam")]
lit = pd.concat([lit, pd.DataFrame(biz, columns=lit.columns)])
lit["Ort."] = lit[["WT", "TC", "ET"]].mean(1)
lit = lit.sort_values("Ort.", ascending=False).set_index("Yöntem")[["WT", "TC", "ET", "Ort.", "Not"]]
display(lit.round(1))

fig, ax = plt.subplots(figsize=(7, 3.6))
renk = [RENK["U-Hibrit-B"] if i.startswith("Bizim") else "#c9c8c2" for i in lit.index[::-1]]
ax.barh(range(len(lit)), lit["Ort."].values[::-1], color=renk)
ax.set_yticks(range(len(lit)), lit.index[::-1], fontsize=8); ax.set_xlim(40, 90); ax.grid(axis="y", visible=False)
ax.set_xlabel("15 kombinasyon ortalaması, Dice (%)"); plt.tight_layout(); plt.show()
''')

# =============================================================================================== 12. çıkarım
md(r"""
## 12. Final modelle çıkarım: örnek segmentasyonlar

Final model (U-Hibrit-B, e70) ve taban (B-devam) yüklenir; bir doğrulama hastasında dört farklı sekans durumunda
segmentasyon gösterilir. **Hasta seçimi kuralı (seçici olmamak için önceden sabit):** yalnız T1 verildiğindeki
kazancı (U-Hibrit-B − B-devam), ET içeren doğrulama çekimleri arasında **medyana en yakın** çekim. Yani tipik bir
örnek; en iyi örnek değil.

Renkler: yeşil = ödem (WT − TC), kırmızı = nekroz (TC − ET), sarı = kontrast tutan tümör (ET). TTA'sız tek geçiş;
başlıklardaki Dice değerleri gösterilen kesit için değil, bütün 3B hacim içindir.
""")
kod(r'''
CIKARIM = agirlik_var and veri_var
if not CIKARIM:
    print("Ağırlık ya da veri yok; bu bölüm atlandı. Yollar için 'Nasıl çalıştırılır' bölümüne bakın.")
else:
    from asama2_egitim import yukleyici
    from asama2_paket import asama1_ortami
    from asama3_olc15 import b_yukle, hibrit_yukle

    o = asama1_ortami(Path(tempfile.gettempdir()) / "annbrats-defter", CIHAZ.type, korumali=False)
    os.chdir(KOD)  # asama1_ortami çalışma klasörünü değiştirir
    paket = V.Paket(PAKET.resolve())
    veri = V.Asama2Veri(o, paket)
    hibrit, hibrit_ad = hibrit_yukle(AGIRLIK / "asama3/U-Hibrit-B", paket)
    genel, genel_ad, _ = b_yukle(AGIRLIK / "asama2/B-devam", paket)
    hibrit, genel = hibrit.to(CIHAZ).eval(), genel.to(CIHAZ).eval()
    print("Yüklendi:", hibrit_ad, "·", genel_ad)

    # Hasta seçimi: yalnız T1 açıkken kazancı medyana en yakın, ET içeren doğrulama çekimi.
    o15 = pd.read_csv(SONUC / "asama3/olcum15-U-Hibrit-B/olcum15.csv", dtype={"acik": str, "hasta": str})
    t1 = o15[o15.acik == "1000"].pivot_table(index="cekim", columns="model", values=["ort", "et"])
    et_var = (t1["et"].filter(like="B-devam").iloc[:, 0] < 1) | (t1["et"].filter(like="U-Hibrit-B").iloc[:, 0] < 1)
    kaz = (t1["ort"].filter(like="U-Hibrit-B").iloc[:, 0] - t1["ort"].filter(like="B-devam").iloc[:, 0])[et_var]
    cekim = (kaz - kaz.median()).abs().idxmin()
    print(f"Seçilen çekim: {cekim} (yalnız T1 kazancı {100*kaz[cekim]:+.1f}, medyan {100*kaz.median():+.1f})")
''')
kod(r'''
@torch.no_grad()
def segmente_et(model, x_tam, acik):
    """x_tam: (1, 8, 128³) dört sekanslı giriş; acik: '1010' gibi (T1 T1c T2 FLAIR). Dönen: olasılık (1, 3, 128³)."""
    a = torch.tensor([[float(c) for c in acik]], device=x_tam.device)
    a5 = a[:, :, None, None, None]
    x = torch.cat((x_tam[:, :4] * a5, a5.expand(-1, -1, *x_tam.shape[2:])), 1)
    return V.tta_tahmin(model, x, 1)


def etiket_rengi(b):
    """b: (3, H, W) ikili WT, TC, ET → RGBA katman."""
    rgba = np.zeros((*b.shape[1:], 4))
    rgba[b[0] & ~b[1]] = (0.20, 0.75, 0.35, 0.55)   # ödem
    rgba[b[1] & ~b[2]] = (0.85, 0.20, 0.20, 0.65)   # nekroz
    rgba[b[2]] = (1.00, 0.85, 0.10, 0.80)           # ET
    return rgba


if CIKARIM:
    yigin = next(iter(yukleyici(veri, [(cekim, (), False)], 1, 0, CIHAZ)))
    x_tam, hedef = V.girdi_kur(yigin, "B", CIHAZ)
    gercek = hedef > 0.5
    z = int(gercek[0, 0].sum((0, 1)).argmax())  # tümörün en geniş olduğu eksenel kesit
    DURUMLAR = [("1111", "4 sekans"), ("1011", "T1c yok"), ("0001", "Yalnız FLAIR"), ("1000", "Yalnız T1")]
    goster = lambda t: np.rot90(t[..., z].cpu().numpy())

    fig, eksen = plt.subplots(len(DURUMLAR), 4, figsize=(10.5, 2.75 * len(DURUMLAR)))
    for i, (acik, ad) in enumerate(DURUMLAR):
        arka_kanal = 3 if acik[3] == "1" else acik.index("1")
        arka = goster(x_tam[0, arka_kanal])
        arka = np.where(arka == 0, np.nan, arka)  # beyin dışı siyah
        tahmin = {}
        for mad, model in (("B-devam", genel), ("U-Hibrit-B", hibrit)):
            ikili = V.ayrik(segmente_et(model, x_tam, acik))
            d = V.dice_skoru(ikili, gercek)[0].tolist()
            tahmin[mad] = (ikili[0], d)
        paneller = [(f"Girdi ({ad}) · {SEK_AD[SEK[arka_kanal]]} gösteriliyor", None),
                    ("Gerçek etiket", gercek[0])] + [
                    (f"{m}\nWT {d[0]:.2f} · TC {d[1]:.2f} · ET {d[2]:.2f}", b) for m, (b, d) in tahmin.items()]
        for j, (baslik, b) in enumerate(paneller):
            ax = eksen[i, j]
            gri = plt.cm.gray.copy(); gri.set_bad("black")
            ax.imshow(arka, cmap=gri, vmin=np.nanpercentile(arka, 1), vmax=np.nanpercentile(arka, 99.5)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if b is not None:
                ax.imshow(etiket_rengi(np.stack([goster(b[k]) for k in range(3)])))
            ax.set_title(baslik, fontsize=8)
    fig.suptitle(f"{cekim} · eksenel kesit {z} (128³) · Dice değerleri bütün 3B hacim için", fontsize=9)
    plt.tight_layout()
    fig.savefig(RAPOR / "sekil-ornek-segmentasyon.png", dpi=170, bbox_inches="tight")
    plt.show()
''')
md(r"""
Tek bir hastayla genelleme yapılamaz; amaç modelin çıktısını göstermek. Sayısal karşılaştırma bölüm 8–9'daki
170 hastalık ölçümlerdedir.
""")

# =============================================================================================== 13. sonuç
md(r"""
## 13. Sonuç

- **Eksik sekansı tahmin etmek segmentasyona yaramadı.** Aşama 1 parlaklık düzeyinde, ek deney öğrenilmiş özellik
  düzeyinde aynı sonucu verdi: tahmin edilebilen kısım zaten bilinen bilgi.
- **Her sekansı ayrı bir uzmanla kullanmak yaradı.** Uzmanlar tek sekansta genel modeli 3–5 puan geçti.
- **Final model U-Hibrit-B** (45 M parametre): kilitli testte 15 kombinasyon ortalaması **80,2 Dice**
  (WT 88,7 / TC 82,1 / ET 69,7); genel modele göre **+2,9 [+2,5; +3,3]**, 15 kombinasyonun hepsinde önde. Kazanç en
  çok az sekanslı, klinik olarak en zor durumlarda.
- **Sınırlar:** 1,9 mm çözünürlük (ET'nin ince halkası), tek tohum, genel modelden ~3,5 kat büyük kapasite ve daha
  uzun toplam eğitim. Literatürde PMTM düzeyinde, en iyilerin ~3 puan altında.
""")

nb = nbf.v4.new_notebook(cells=hucreler, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
yol = DEPO / "codebase" / "AnnBRATs-final.ipynb"
nbf.write(nb, yol)
print("yazıldı:", yol, len(hucreler), "hücre")
