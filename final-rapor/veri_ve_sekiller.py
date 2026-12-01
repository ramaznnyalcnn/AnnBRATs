"""Final raporu için sayıları tek bir veriler.json'da toplar ve şekilleri (PNG, 200 dpi) üretir.

python3 final-rapor/veri_ve_sekiller.py
U-Hibrit-B'nin 15 kombinasyon ölçümü yoksa ilgili satırlar boş kalır.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

KOK = Path(__file__).resolve().parents[1]
CIKTI = Path(__file__).resolve().parent
S3 = KOK / "calisma/codebase/sonuclar/asama3"
A1 = KOK / "AnnBRATs/codebase/sonuclar/asama1-v4/tam/dinamik-tam"
DEG = KOK / "degerlendirme/resmi"

# Görsel düzen (dataviz başvuru paleti, açık mod)
YUZEY, METIN, IKINCIL, IZGARA = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
NOTR = "#9b9a95"
RENK = {"B-devam": NOTR, "U-Hibrit": "#eb6834", "U-Hibrit-B": "#2a78d6", "Yönlendirme": "#1baf7a",
        "Uzman": "#1baf7a"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": IZGARA, "axes.labelcolor": IKINCIL,
    "xtick.color": IKINCIL, "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": YUZEY, "axes.facecolor": YUZEY, "text.color": METIN,
})
SEK = ["t1n", "t1c", "t2w", "t2f"]
SEK_AD = {"t1n": "T1", "t1c": "T1c", "t2w": "T2", "t2f": "FLAIR"}


def acik_ad(kod):
    return "+".join(SEK_AD[s] for s, b in zip(SEK, kod) if b == "1")


def oku_csv(yol):
    with open(yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


veri = {}

# ---------- Aşama 1: T1c hedefi, 7 açık küme ----------
a1 = []
for r in oku_csv(A1 / "Asama1-28-kosul.csv"):
    if r["hedef"] == "T1c" and r["bolge"] in ("Beyin", "ET"):
        a1.append({k: r[k] for k in ("acik", "bolge", "mae", "mae_sifir", "mae_kopya", "mae_atlas", "kapsama90",
                                      "genislik90", "spearman")})
veri["asama1_t1c"] = a1
ozet28 = {}
for r in oku_csv(A1 / "Asama1-28-kosul.csv"):
    ozet28.setdefault(r["bolge"], []).append(r)
veri["asama1_genel"] = {
    b: {k: sum(float(r[k]) for r in rs) / len(rs) for k in ("mae", "mae_sifir", "mae_kopya", "mae_atlas", "kapsama90")}
    | {"kopyayi_gecen": sum(float(r["mae"]) < float(r["mae_kopya"]) for r in rs),
       "atlasi_gecen": sum(float(r["mae"]) < float(r["mae_atlas"]) for r in rs), "n": len(rs)}
    for b, rs in ozet28.items()}
veri["asama1_referans"] = oku_csv(A1 / "Asama1-T1c-referans-farklari.csv")

# ---------- Aşama 2 ----------
k2 = oku_csv(DEG / "karsilastirma-dogrulama.csv")
a2 = {}
for r in k2:
    for ad, deger in ((r["model1"], r["ort1"]), (r["model2"], r["ort2"])):
        a2.setdefault(r["grup"], {}).setdefault(ad, {})[r["olcu"]] = float(deger)
veri["asama2"] = a2
veri["asama2_fark"] = [r for r in k2 if r["olcu"] == "ort"]
veri["asama2_ablasyon"] = oku_csv(DEG / "ablasyon-ozet.csv")
veri["asama2_doz"] = json.loads((DEG / "doz-ozet.json").read_text())

# ---------- Aşama 3: uzmanlar ----------
uzman = {}
for s in SEK:
    o = json.loads((S3 / f"olcum-{s}" / f"ozet-{s}.json").read_text())
    uzman[s] = o
veri["uzmanlar"] = uzman

# ---------- Aşama 3: 15 kombinasyon ----------
olc = {}
for klasor in ("olcum15-U-Hibrit", "olcum15-U-Hibrit-B"):
    yol = S3 / klasor / "ozet15.json"
    if yol.exists():
        o = json.loads(yol.read_text())
        for ad, v in o.items():
            temiz = ad.split("@")[0]
            if temiz.startswith("yonlendirme["):
                temiz = "Yönlendirme[" + temiz[len("yonlendirme["):].split("@")[0] + "]"
            if temiz == "uzman":
                temiz = "Uzman"
            olc.setdefault(temiz, v)
veri["olcum15"] = olc


# ---------- Kilitli test: 15 kombinasyon (188 çekim, bir kez; y_ = özgün 240×240×155 ızgara) ----------
def ad_temizle(ad):
    temiz = ad.split("@")[0]
    if temiz.startswith("yonlendirme["):
        temiz = "Yönlendirme[" + temiz[len("yonlendirme["):].split("@")[0] + "]"
    return "Uzman" if temiz == "uzman" else temiz


for yol in (S3 / "test15" / "ozet15.json", KOK / "codebase/sonuclar/asama3/test15/ozet15.json"):
    if yol.exists():
        veri["test15"] = {ad_temizle(ad): v for ad, v in json.loads(yol.read_text()).items()}
        break

# ---------- Eğitim eğrileri ----------
egri = {}
for ad, yol in (("U-Hibrit-B", "kaggle-cikti/brats-asama3-hibrit-t4-3/codebase/sonuclar/asama2/U-Hibrit-B/epochlar.csv"),
                ("U-Hibrit", "kaggle-cikti/brats-asama3-hibrit/codebase/sonuclar/asama2/U-Hibrit/epochlar.csv"),
                ("B-devam", "calisma/codebase/sonuclar/asama2/B-devam/epochlar.csv")):
    rs = oku_csv(KOK / yol)
    egri[ad] = [(int(r["epoch"]), float(r["dog_ort"]), float(r.get("egt_ort") or "nan")) for r in rs]
veri["egriler"] = {k: {"en_iyi": max(v, key=lambda t: t[1]), "son": v[-1], "n": len(v)} for k, v in egri.items()}

(CIKTI / "veriler.json").write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad, dpi=200, bbox_inches="tight", facecolor=YUZEY)
    plt.close(fig)


# ---------- Şekil: hibrit mimarisi ----------
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.set_xlim(0, 100), ax.set_ylim(0, 52), ax.axis("off")


def kutu(x, y, w, h, yazi, renk, kenar=None, kalin=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=renk,
                                ec=kenar or renk, lw=1.0))
    ax.text(x + w / 2, y + h / 2, yazi, ha="center", va="center", fontsize=8,
            fontweight="bold" if kalin else "normal", color=METIN)


def ok(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=IKINCIL, lw=0.9,
                                                        shrinkA=0, shrinkB=0))


girdiler = [("T1", "U1 kodlayıcısı"), ("T1c", "U4 kodlayıcısı"), ("T2", "U2 kodlayıcısı"), ("FLAIR", "U3 kodlayıcısı"),
            ("Eldeki tüm\nsekanslar", "B-devam kodlayıcısı")]
for i, (g, k) in enumerate(girdiler):
    y = 44 - i * 9.5
    b_kolu = i == 4
    kutu(1, y, 11, 6, g, "#f1f0ec")
    kutu(17, y, 21, 6, k, "#d6e6f8" if not b_kolu else "#fbe1d6", kenar="#2a78d6" if not b_kolu else "#eb6834")
    ok(12.6, y + 3, 16.4, y + 3)
    ok(38.6, y + 3, 44.4, 25)
kutu(45, 16, 24, 18, "Her seviyede:\nmaskeli ortalama\n+ erişim kapısı\n(darboğazda\nsekanslar arası dikkat)", "#eef6ef",
     kenar="#1baf7a")
ok(69.6, 25, 72.4, 25)
kutu(73, 19, 13, 12, "B-devam\nçözücüsü", "#f1f0ec", kenar=NOTR)
ok(86.6, 25, 89.4, 25)
kutu(90, 19, 9, 12, "WT\nTC\nET", "#ffffff", kenar=METIN, kalin=True)
ax.text(46, 8.5, "F = (Σ aₘFₘ + F_B) / (Σ aₘ + 1)\naₘ = 1 sekans varsa, 0 yoksa", fontsize=7.5, color=IKINCIL,
        va="top")
ax.text(17, 1.2, "Turuncu kol yalnız U-Hibrit-B'de var; ortalamaya her zaman katılır.", fontsize=7, color=IKINCIL)
kaydet(fig, "sekil-hibrit-mimari.png")

# ---------- Şekil: eğitim eğrileri ----------
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for ad in ("U-Hibrit-B", "U-Hibrit"):
    e = [t[0] for t in egri[ad]]
    v = [t[1] for t in egri[ad]]
    ax.plot(e, v, color=RENK[ad], lw=1.6, label=ad)
    eb = max(egri[ad], key=lambda t: t[1])
    ax.plot([eb[0]], [eb[1]], "o", ms=6, color=RENK[ad], mec=YUZEY, mew=1.5)
    ax.annotate(f"en iyi e{eb[0]}: {eb[1]:.3f}", (eb[0], eb[1]), xytext=(4, 6), textcoords="offset points",
                fontsize=7.5, color=METIN)
bd = max(egri["B-devam"], key=lambda t: t[1])
ax.axhline(bd[1], color=NOTR, lw=1.2, ls="--")
ax.text(101, bd[1], f"B-devam en iyi\n(e{bd[0]}: {bd[1]:.3f})", fontsize=7, color=IKINCIL, va="center")
ax.axvspan(0.5, 3.5, color="#f1f0ec", lw=0)
ax.text(2, 0.743, "kodlayıcılar\ndonuk", fontsize=6.5, color=IKINCIL, ha="center")
ax.set_xlabel("Epoch"), ax.set_ylabel("Doğrulama Dice ortalaması\n(WT, TC, ET; TTA'sız)")
ax.set_xlim(0, 100), ax.set_ylim(0.74, 0.80)
ax.legend(loc="lower right", ncol=2)
kaydet(fig, "sekil-egitim-egrisi.png")

# ---------- Şekil: açık sekans sayısına göre ----------
modeller = [m for m in ("B-devam", "U-Hibrit", "U-Hibrit-B") if m in olc]
yon = "Yönlendirme[U-Hibrit-B]" if "Yönlendirme[U-Hibrit-B]" in olc else "Yönlendirme[U-Hibrit]"
gruplar = [("gizli3", "1 sekans"), ("gizli2", "2 sekans"), ("gizli1", "3 sekans"), ("gizli0", "4 sekans"),
           ("hepsi", "15 kombinasyon\nortalaması")]
seriler = modeller + ([yon] if yon in olc else [])
fig, ax = plt.subplots(figsize=(6.6, 3.0))
gen = 0.8 / len(seriler)
for i, m in enumerate(seriler):
    xs, ys = [], []
    for j, (g, _) in enumerate(gruplar):
        if g in olc[m]:
            xs.append(j + (i - (len(seriler) - 1) / 2) * gen)
            ys.append(olc[m][g]["ort"] * 100)
    renk = RENK["Yönlendirme"] if m.startswith("Yönlendirme") else RENK[m]
    ad = "Yönlendirme (tek sekansta uzman)" if m.startswith("Yönlendirme") else m
    cubuk = ax.bar(xs, ys, gen * 0.92, color=renk, label=ad)
    if m in ("U-Hibrit-B",) or (m == "U-Hibrit" and "U-Hibrit-B" not in olc):
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.4, f"{y:.1f}", ha="center", fontsize=6.5, color=METIN)
ax.set_xticks(range(len(gruplar)), [g[1] for g in gruplar])
ax.set_ylim(60, 90), ax.set_ylabel("Dice ortalaması (%)")
ax.legend(loc="upper left", ncol=2, fontsize=7.5)
kaydet(fig, "sekil-sekans-sayisi.png")

# ---------- Şekil: tek sekans ----------
fig, ax = plt.subplots(figsize=(6.4, 2.8))
seri = [("B-devam", lambda s: uzman[s][next(k for k in uzman[s] if k.startswith("B-devam"))]["ort"]),
        ("Uzman", lambda s: uzman[s][next(k for k in uzman[s] if k.startswith("U"))]["ort"])]
if "U-Hibrit-B" in olc:
    seri.append(("U-Hibrit-B", lambda s: olc["U-Hibrit-B"]["acik" + "".join("1" if t == s else "0" for t in SEK)]["ort"]))
gen = 0.8 / len(seri)
sira = ["t1n", "t2w", "t2f", "t1c"]
for i, (ad, f) in enumerate(seri):
    xs = [j + (i - (len(seri) - 1) / 2) * gen for j in range(4)]
    ys = [f(s) * 100 for s in sira]
    ax.bar(xs, ys, gen * 0.92, color=RENK[ad], label="Uzman (U1–U4)" if ad == "Uzman" else ad)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.5, f"{y:.1f}", ha="center", fontsize=6.5, color=METIN)
ax.set_xticks(range(4), [f"Yalnız {SEK_AD[s]}" for s in sira])
ax.set_ylim(50, 88), ax.set_ylabel("Dice ortalaması (%)")
ax.legend(loc="upper left", ncol=3, fontsize=7.5)
kaydet(fig, "sekil-tek-sekans.png")

# ---------- Şekil: literatür ----------
lit = [("HeMIS (2016)¹", 45.9), ("Zhou ve ark. (2020)²", 48.5), ("U-HVED¹", 71.2), ("mmFormer (2022)¹", 77.4),
       ("RFNet (2021)¹", 77.9), ("PMTM (2026)", 80.5), ("M3AE (2023)¹", 81.7), ("LASSNet (2026)", 83.2),
       ("IM-Fuse (2025)", 83.3), ("UniME (2026)", 83.5)]
biz = [("Bizim B (e77)", 75.2)]
if "B-devam" in olc:
    biz.append(("Bizim B-devam", olc["B-devam"]["hepsi"]["ort"] * 100))
if "U-Hibrit" in olc:
    biz.append(("Bizim U-Hibrit", olc["U-Hibrit"]["hepsi"]["ort"] * 100))
if "U-Hibrit-B" in olc:
    biz.append(("Bizim U-Hibrit-B", olc["U-Hibrit-B"]["hepsi"]["ort"] * 100))
hepsi = sorted(lit + biz, key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for i, (ad, d) in enumerate(hepsi):
    bizden = ad.startswith("Bizim")
    ax.barh(i, d, 0.7, color="#2a78d6" if bizden else "#c9c8c2")
    ax.text(d + 0.6, i, f"{d:.1f}", va="center", fontsize=7, color=METIN, fontweight="bold" if bizden else "normal")
ax.set_yticks(range(len(hepsi)), [a for a, _ in hepsi], fontsize=7.5)
ax.set_xlim(40, 90), ax.set_xlabel("15 kombinasyon ortalaması, (WT + TC + ET) / 3 Dice (%)")
ax.grid(axis="y", visible=False)
kaydet(fig, "sekil-literatur.png")
print("tamam:", sorted(p.name for p in CIKTI.glob("sekil-*.png")))

# ---------- Ek deney: bilgi matrisi ----------
import random as _r
from collections import defaultdict as _dd

BM = S3 / "bilgi-matrisi"
if (BM / "r2-ozet.csv").exists() and (BM / "zar-cekim.csv").exists():
    r2 = oku_csv(BM / "r2-ozet.csv")
    ozet_r2 = {}
    for l in ("3", "4"):
        for b in ("beyin", "WT", "ET", "saglam"):
            x = [t for t in r2 if t["seviye"] == l and t["bolge"] == b]
            ozet_r2[f"s{l}_{b}"] = dict(tam=sum(float(t["r2_tam"]) for t in x) / len(x),
                                        yerel=sum(float(t["r2_yerel"]) for t in x) / len(x),
                                        tam_kazanir=sum(float(t["r2_tam"]) > float(t["r2_yerel"]) for t in x))
    zr = oku_csv(BM / "zar-cekim.csv")

    def zar_ozet(sec):
        kisi = _dd(lambda: [[], [], []])
        for x in zr:
            if sec(x):
                for i, k in enumerate(("yalniz_S", "S_arti_tahmin", "S_arti_gercek_s34")):
                    kisi[x["hasta"]][i].append(float(x[k]))
        H = sorted(kisi)
        ort = [[sum(kisi[h][i]) / len(kisi[h][i]) for h in H] for i in range(3)]
        fark = [t - y for t, y in zip(ort[1], ort[0])]
        g = _r.Random(0)
        bs = sorted(sum(fark[g.randrange(len(H))] for _ in H) / len(H) for _ in range(2000))
        return dict(yalniz=sum(ort[0]) / len(H), tahmin=sum(ort[1]) / len(H), gercek=sum(ort[2]) / len(H),
                    ga=[bs[50], bs[1949]])

    zar_ozetleri = [
        ("28 çiftin hepsi", zar_ozet(lambda x: True)),
        ("1 sekans eldeyken", zar_ozet(lambda x: x["k"] == "1")),
        ("2 sekans eldeyken", zar_ozet(lambda x: x["k"] == "2")),
        ("3 sekans eldeyken", zar_ozet(lambda x: x["k"] == "3")),
        ("Yalnız T1 → T2", zar_ozet(lambda x: x["S"] == "T1" and x["hedef"] == "T2")),
        ("T1 + T2 + FLAIR → T1c (yalnız ET)", zar_ozet(lambda x: x["S"] == "T1+T2+FLAIR" and x["bolge"] == "ET")),
    ]
    veri["bilgi_matrisi"] = dict(r2=ozet_r2, zar=zar_ozetleri,
                                 tablo=[t for t in r2 if t["seviye"] == "3" and t["bolge"] in ("WT", "ET")])
    (CIKTI / "veriler.json").write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")

    # Isı haritası: hedef × eldeki küme, seviye 3, ET bölgesi, attention'lı model
    hedefler = ["T1", "T1c", "T2", "FLAIR"]
    kumeler = [t["S"] for t in r2 if t["seviye"] == "3" and t["bolge"] == "ET"]
    kumeler = sorted(set(kumeler), key=lambda s: (s.count("+"), [hedefler.index(p) for p in s.split("+")]))
    deger = {(t["S"], t["hedef"]): float(t["r2_tam"]) for t in r2 if t["seviye"] == "3" and t["bolge"] == "ET"}
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    import numpy as _np
    Z = _np.full((len(hedefler), len(kumeler)), _np.nan)
    for i, h in enumerate(hedefler):
        for j, s in enumerate(kumeler):
            if (s, h) in deger:
                Z[i, j] = deger[(s, h)]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("mavi", ["#eaf2fb", "#2a78d6", "#0d3a73"])
    cmap.set_bad("#f4f3ef")
    im = ax.imshow(Z, cmap=cmap, vmin=0.6, vmax=0.8, aspect="auto")
    for i in range(len(hedefler)):
        for j in range(len(kumeler)):
            if not _np.isnan(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if Z[i, j] > 0.685 else METIN)
    ax.set_xticks(range(len(kumeler)), [s.replace("+", "+\n") for s in kumeler], fontsize=6)
    ax.set_yticks(range(len(hedefler)), [f"→ {h}" for h in hedefler], fontsize=7.5)
    ax.grid(False)
    ax.set_xlabel("Eldeki sekanslar", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("R² (ET bölgesi)", fontsize=7)
    kaydet(fig, "sekil-bilgi-matrisi.png")
    print("bilgi matrisi şekli tamam")
