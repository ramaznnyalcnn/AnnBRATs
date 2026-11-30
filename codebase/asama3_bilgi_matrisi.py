"""Sekanslar arası bilgi matrisi: eldeki sekans(lar)dan eksik sekansın UZMAN ÖZELLİKLERİ ne kadar bilinebilir?

Soru (30 Kasım 2026): yalnız T1 verildiğinde T1c, T2 ve FLAIR hakkında; T1 + T2 verildiğinde T1c ve FLAIR hakkında ...
ne bilinebilir? 28 (eldeki küme S, hedef m ∉ S) çiftinin hepsi. Aşama 1 aynı soruyu YOĞUNLUK düzeyinde sordu;
burada segmentasyon için öğrenilmiş özellik düzeyinde soruyoruz.

Düzen: U-Hibrit-B (e70) tamamen dondurulur. Her uzman kodlayıcısı yalnız kendi sekansını gördüğü için sekans m'nin
özelliği F_m, S'den bağımsızdır; bu yüzden bir kez çıkarılıp önbelleğe alınır (seviye 3: 192 × 16³, seviye 4: 384 × 8³).

  Tamamlayıcı (attention): her sekansın kendi giriş projeksiyonu; eldeki sekansların tokenları önce birbirine bakar
    (öz-dikkat), sonra hedef sekansın her konumu için öğrenilmiş bir sorgu (hedef kimliği + konum) bu tokenlara bakar
    (2 çapraz dikkat bloğu) ve F̂_m'yi üretir. Kayıp: beyin tokenlarında normalize özellikte MSE.
  Yerel (dikkatsiz referans): aynı konumdaki eldeki özelliklerin doğrusal haritası, F̂_m(p) = b_m + ort_j W_jm F_j(p).
  Atlas: eğitim hastalarında hedef sekansın konum başına ortalama özelliği (R² = 0 noktası).

Ölçüm (doğrulama, 185 çekim): her çift ve bölge (beyin, WT, ET, sağlam doku) için R² = 1 − SSE / SS_atlas.
Dice sondası: dondurulmuş hibritte F̂_m, seviye 3–4'te eksik sekansın yerine konur (seviye 0–2'de yok kabul edilir):
  yalnız S  ·  S + F̂_m  ·  S + gerçek F_m (yalnız seviye 3–4; bu düzeneğin tavanı). Geri kazanım = (F̂ − S) / (tavan − S).

  python asama3_bilgi_matrisi.py onbellek --paket P --hibrit sonuclar/asama3/U-Hibrit-B --cikti D
  python asama3_bilgi_matrisi.py egit --cikti D --seviye 3   (ve --seviye 4)
  python asama3_bilgi_matrisi.py olc  --cikti D
  python asama3_bilgi_matrisi.py zar  --paket P --hibrit sonuclar/asama3/U-Hibrit-B --cikti D
"""
import argparse
import csv
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import asama2_veri as V
from asama2_egitim import yukleyici
from asama2_paket import asama1_ortami

M = len(V.SEKANSLAR)
AD = {"t1n": "T1", "t1c": "T1c", "t2w": "T2", "t2f": "FLAIR"}
SEVIYELER = (3, 4)
CIFTLER = [(S, m) for m in range(M) for k in (1, 2, 3) for S in itertools.combinations([j for j in range(M) if j != m], k)]
BOLGELER = ("beyin", "WT", "ET", "saglam")


def kume_ad(S):
    return "+".join(AD[V.SEKANSLAR[j]] for j in S)


# ---------------------------------------------------------------------------------------------- önbellek
def ortam(args, cikti):
    o = asama1_ortami(cikti / "asama1-ortami", "cuda", korumali=False)
    paket = V.Paket(args.paket.resolve())
    return o, paket, V.Asama2Veri(o, paket)


def hibrit_al(yol, paket, cihaz):
    from asama3_olc15 import hibrit_yukle
    sarici, ad = hibrit_yukle(yol, paket)
    return sarici.hibrit.to(cihaz).eval(), ad


def maskeler(x, hedef, olcek):
    """Token başına oranlar: beyin (herhangi bir sekans ≠ 0), WT, ET. (n, 3, S³)"""
    beyin = (x[:, :M].abs().sum(1, keepdim=True) > 0).float()
    m = torch.cat((beyin, hedef[:, 0:1].float(), hedef[:, 2:3].float()), 1)
    return F.avg_pool3d(m, olcek).flatten(2)


@torch.no_grad()
def onbellek(args):
    cikti = args.cikti.resolve()
    (cikti / "ozellik").mkdir(parents=True, exist_ok=True)
    cihaz = torch.device("cuda")
    o, paket, veri = ortam(args, cikti)
    h, ad = hibrit_al(args.hibrit, paket, cihaz)
    cekimler = paket.cekimler("egitim") + paket.cekimler("dogrulama")
    eksik = [c for c in cekimler if not (cikti / "ozellik" / f"{c}.pt").exists()]
    print(f"{ad}: {len(cekimler)} çekim, {len(eksik)} eksik", flush=True)
    t0 = time.time()
    for n, yigin in enumerate(yukleyici(veri, [(c, (), False) for c in eksik], 1, 3, cihaz), 1):
        x, hedef = V.girdi_kur(yigin, "B", cihaz)
        with torch.autocast("cuda", dtype=torch.float16):
            oz = h.ozellikler(x[:, :M], list(range(M)), [False] * M)
        kayit = {f"f{l}": torch.stack([oz[m][l][0] for m in range(M)]).half().cpu() for l in SEVIYELER}
        for l in SEVIYELER:
            kayit[f"m{l}"] = maskeler(x, hedef, 2 ** l)[0].half().cpu()
        torch.save(kayit, cikti / "ozellik" / f"{yigin['cekim'][0]}.pt")
        if n % 50 == 0:
            print(f"{n}/{len(eksik)} · {(time.time() - t0) / n:.2f} sn/çekim", flush=True)
    bolum = {"egitim": paket.cekimler("egitim"), "dogrulama": paket.cekimler("dogrulama"),
             "hasta": {c: o["hasta"][c] for c in cekimler}, "hibrit": ad}
    (cikti / "bolum.json").write_text(json.dumps(bolum, ensure_ascii=False), encoding="utf-8")

    # Normalizasyon ve atlas: eğitim çekimlerinde, beyin tokenlarında.
    ist = {}
    for l in SEVIYELER:
        top = top2 = say = atlas = atlas_say = 0
        for c in bolum["egitim"]:
            k = torch.load(cikti / "ozellik" / f"{c}.pt")
            f = k[f"f{l}"].float().flatten(2)  # (M, C, N)
            b = (k[f"m{l}"][0].float() > 0.5)
            top = top + (f * b).sum(2)
            top2 = top2 + (f * f * b).sum(2)
            say = say + b.sum()
        ort = top / say
        std = (top2 / say - ort ** 2).clamp_min(1e-6).sqrt()
        for c in bolum["egitim"]:
            k = torch.load(cikti / "ozellik" / f"{c}.pt")
            f = (k[f"f{l}"].float().flatten(2) - ort[..., None]) / std[..., None]
            b = (k[f"m{l}"][0].float() > 0.5)
            atlas = atlas + f * b
            atlas_say = atlas_say + b
        ist[l] = dict(ort=ort, std=std, atlas=atlas / atlas_say.clamp_min(1))
    torch.save(ist, cikti / "istatistik.pt")
    print("Önbellek ve istatistikler tamam.", flush=True)


# ---------------------------------------------------------------------------------------------- modeller
class Blok(nn.Module):
    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.n1, self.nkv, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.son_dikkat = None
        self.dikkat_kaydet = False

    def forward(self, x, kaynak):
        n, L, d = x.shape
        q = self.q(self.n1(x)).view(n, L, self.bas, -1).transpose(1, 2)
        k, v = self.kv(self.nkv(kaynak)).chunk(2, -1)
        k = k.reshape(n, -1, self.bas, d // self.bas).transpose(1, 2)
        v = v.reshape(n, -1, self.bas, d // self.bas).transpose(1, 2)
        if self.dikkat_kaydet:
            w = torch.softmax(((q @ k.transpose(-1, -2)) / math.sqrt(d // self.bas)).float(), -1)
            self.son_dikkat = w.mean(1).cpu()  # başlar üzerinden ortalama (n, L, Lk)
            y = w.to(v.dtype) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.o(y.transpose(1, 2).reshape(n, L, d))
        return x + self.mlp(self.n2(x))


class Tamamlayici(nn.Module):
    def __init__(self, C, N, d, bas=4, katman=2):
        super().__init__()
        self.giris = nn.ModuleList(nn.Linear(C, d) for _ in range(M))
        self.kaynak_emb = nn.Parameter(torch.zeros(M, d))
        self.hedef_emb = nn.Parameter(torch.randn(M, d) * 0.02)
        self.konum = nn.Parameter(torch.randn(N, d) * 0.02)
        self.oz = Blok(d, bas)
        self.capraz = nn.ModuleList(Blok(d, bas) for _ in range(katman))
        self.cikis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C))

    def forward(self, f, S, m):
        """f: (n, M, C, N) normalize özellik; S: eldeki sekansların indeksleri (yığında ortak); m: hedef indeksi.
        Yalnız S'nin tokenları kullanılır, maske gerekmez."""
        n = f.shape[0]
        kaynak = torch.cat([self.giris[j](f[:, j].transpose(1, 2)) + self.konum + self.kaynak_emb[j] for j in S], 1)
        kaynak = self.oz(kaynak, kaynak)
        q = (self.hedef_emb[m] + self.konum).expand(n, -1, -1)
        for blok in self.capraz:
            q = blok(q, kaynak)
        return self.cikis(q).transpose(1, 2)  # (n, C, N)


class Yerel(nn.Module):
    """Dikkatsiz referans: F̂_m(p) = b_m(p) + (1/|S|) Σ_{j∈S} W_jm F_j(p)."""

    def __init__(self, C, N):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(M, M, C, C))
        self.b = nn.Parameter(torch.zeros(M, C, N))

    def forward(self, f, S, m):
        y = sum(torch.einsum("oc,ncp->nop", self.w[j, m], f[:, j]) for j in S) / len(S)
        return y + self.b[m]


def model_kur(l, ist):
    C, N = ist[l]["ort"].shape[1], ist[l]["atlas"].shape[-1]
    return Tamamlayici(C, N, 128 if l == 3 else 192), Yerel(C, N)


class OzellikVeri(torch.utils.data.Dataset):
    def __init__(self, klasor, cekimler, l):
        self.klasor, self.cekimler, self.l = klasor, cekimler, l

    def __len__(self):
        return len(self.cekimler)

    def __getitem__(self, i):
        k = torch.load(self.klasor / f"{self.cekimler[i]}.pt")
        return k[f"f{self.l}"].flatten(2), k[f"m{self.l}"]


def normalize(f, ist_l, cihaz):
    return (f.to(cihaz).float() - ist_l["ort"].to(cihaz)[..., None]) / ist_l["std"].to(cihaz)[..., None]


def egit(args):
    cikti = args.cikti.resolve()
    l = args.seviye
    cihaz = torch.device("cuda")
    bolum = json.loads((cikti / "bolum.json").read_text())
    ist = torch.load(cikti / "istatistik.pt")
    torch.manual_seed(0)
    tam, yerel = (m.to(cihaz) for m in model_kur(l, ist))
    opt = torch.optim.AdamW(list(tam.parameters()) + list(yerel.parameters()), lr=args.lr, weight_decay=0.01)
    veri = torch.utils.data.DataLoader(OzellikVeri(cikti / "ozellik", bolum["egitim"], l), batch_size=args.yigin,
                                       shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    toplam = args.epoch * len(veri)
    adim, uretec, t0 = 0, random.Random(0), time.time()
    print(f"Seviye {l}: Tamamlayıcı {sum(p.numel() for p in tam.parameters()) / 1e6:.2f} M, Yerel "
          f"{sum(p.numel() for p in yerel.parameters()) / 1e6:.2f} M, {len(veri)} adım/epoch", flush=True)
    for e in range(1, args.epoch + 1):
        kayip_t, kayip_y = [], []
        for f, mk in veri:
            f = normalize(f, ist[l], cihaz)
            S, m = CIFTLER[uretec.randrange(len(CIFTLER))]  # yığın başına bir çift
            gercek = f[:, m]  # (n, C, N)
            beyin = (mk[:, 0].to(cihaz).float() > 0.5).float()[:, None, :]
            for g in opt.param_groups:
                g["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * adim / toplam)) * min(1, (adim + 1) / 100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tahmin_t = tam(f, S, m)
                tahmin_y = yerel(f, S, m)
            kt = (((tahmin_t.float() - gercek) ** 2) * beyin).sum() / (beyin.sum() * gercek.shape[1])
            ky = (((tahmin_y.float() - gercek) ** 2) * beyin).sum() / (beyin.sum() * gercek.shape[1])
            opt.zero_grad(set_to_none=True)
            (kt + ky).backward()
            torch.nn.utils.clip_grad_norm_(list(tam.parameters()) + list(yerel.parameters()), 1.0)
            opt.step()
            adim += 1
            kayip_t.append(kt.item())
            kayip_y.append(ky.item())
        print(f"seviye {l} · epoch {e}/{args.epoch} · MSE tamamlayıcı {sum(kayip_t) / len(kayip_t):.4f} · yerel "
              f"{sum(kayip_y) / len(kayip_y):.4f} · {(time.time() - t0) / 60:.1f} dk", flush=True)
        torch.save(dict(tam=tam.state_dict(), yerel=yerel.state_dict(), epoch=e, seviye=l), cikti / f"model-s{l}.pt")
    return 0


def modelleri_yukle(cikti, ist, cihaz):
    modeller = {}
    for l in SEVIYELER:
        k = torch.load(cikti / f"model-s{l}.pt", map_location="cpu")
        tam, yerel = model_kur(l, ist)
        tam.load_state_dict(k["tam"])
        yerel.load_state_dict(k["yerel"])
        modeller[l] = (tam.to(cihaz).eval(), yerel.to(cihaz).eval())
    return modeller


def tahmin_et(modeller, l, f, S, m, cihaz):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return [mdl(f[None], S, m)[0].float() for mdl in modeller[l]]


# ---------------------------------------------------------------------------------------------- ölçüm: R²
@torch.no_grad()
def olc(args):
    cikti = args.cikti.resolve()
    cihaz = torch.device("cuda")
    bolum = json.loads((cikti / "bolum.json").read_text())
    ist = torch.load(cikti / "istatistik.pt")
    modeller = modelleri_yukle(cikti, ist, cihaz)
    satirlar = []
    for n, c in enumerate(bolum["dogrulama"], 1):
        k = torch.load(cikti / "ozellik" / f"{c}.pt")
        for l in SEVIYELER:
            f = normalize(k[f"f{l}"].flatten(2), ist[l], cihaz)  # (M, C, N)
            mk = k[f"m{l}"].to(cihaz).float()
            bolge = {"beyin": mk[0] > 0.5, "WT": (mk[0] > 0.5) & (mk[1] > 0.25), "ET": (mk[0] > 0.5) & (mk[2] > 0.1),
                     "saglam": (mk[0] > 0.5) & (mk[1] == 0)}
            for S, m in CIFTLER:
                gercek = f[m]
                atlas = ist[l]["atlas"][m].to(cihaz)
                t, y = tahmin_et(modeller, l, f, S, m, cihaz)
                for b, sec in bolge.items():
                    if not sec.any():
                        continue
                    s = sec[None, :].float()
                    sst = (((gercek - atlas) ** 2) * s).sum().item()
                    satirlar.append(dict(cekim=c, hasta=bolum["hasta"][c], seviye=l, S=kume_ad(S), hedef=AD[V.SEKANSLAR[m]],
                                         k=len(S), bolge=b, token=int(sec.sum()), sst=sst,
                                         sse_tam=(((gercek - t) ** 2) * s).sum().item(),
                                         sse_yerel=(((gercek - y) ** 2) * s).sum().item()))
        if n % 20 == 0:
            print(f"{n}/{len(bolum['dogrulama'])}", flush=True)
    with (cikti / "r2-cekim.csv").open("w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, list(satirlar[0]))
        yaz.writeheader()
        yaz.writerows(satirlar)
    ozet = {}
    for s in satirlar:
        anahtar = (s["seviye"], s["S"], s["hedef"], s["bolge"])
        o = ozet.setdefault(anahtar, dict(sst=0, sse_tam=0, sse_yerel=0))
        for x in o:
            o[x] += s[x]
    tablo = [dict(seviye=l, S=S, hedef=h, bolge=b, r2_tam=1 - v["sse_tam"] / v["sst"], r2_yerel=1 - v["sse_yerel"] / v["sst"])
             for (l, S, h, b), v in ozet.items()]
    with (cikti / "r2-ozet.csv").open("w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, list(tablo[0]))
        yaz.writeheader()
        yaz.writerows(tablo)
    for l in SEVIYELER:
        print(f"\nSeviye {l}: R² (atlasa göre), tamamlayıcı / yerel — bölge WT")
        for r in tablo:
            if r["seviye"] == l and r["bolge"] == "WT":
                print(f"  {r['S']:>14s} → {r['hedef']:<6s} {r['r2_tam']:+.3f} / {r['r2_yerel']:+.3f}")
    return 0


# ---------------------------------------------------------------------------------------------- Dice sondası
def birlestir_seviyeli(h, oz, a_l, genel):
    """UHibrit.birlestir'in seviye başına erişimli hali. oz[m][l] None olabilir; a_l[l]: (1, M)."""
    birlesik = []
    L = len(h.kapilar)
    for l in range(L):
        a = a_l[l]
        toplam = genel[l]
        for m in range(M):
            if a[0, m] > 0:
                toplam = toplam + oz[m][l]
        f = toplam / (a.sum() + 1)
        f = h.kapilar[l](f, a)
        if l == L - 1:
            f = h.iliski(f, [oz[m][l] if a[0, m] > 0 else None for m in range(M)], a)
        birlesik.append(f)
    return birlesik


@torch.no_grad()
def zar(args):
    cikti = args.cikti.resolve()
    cihaz = torch.device("cuda")
    o, paket, veri = ortam(args, cikti)
    h, ad = hibrit_al(args.hibrit, paket, cihaz)
    bolum = json.loads((cikti / "bolum.json").read_text())
    ist = torch.load(cikti / "istatistik.pt")
    modeller = modelleri_yukle(cikti, ist, cihaz)
    dogrulama = bolum["dogrulama"][: args.sinir or None]
    satirlar, t0 = [], time.time()
    for n, yigin in enumerate(yukleyici(veri, [(c, (), False) for c in dogrulama], 1, 3, cihaz), 1):
        c = yigin["cekim"][0]
        x, hedef = V.girdi_kur(yigin, "B", cihaz)
        gercek_seg = hedef > 0.5
        goruntu = x[:, :M]
        with torch.autocast("cuda", dtype=torch.float16):
            oz = h.ozellikler(goruntu, list(range(M)), [False] * M)
        fn = {l: normalize(torch.stack([oz[m][l][0] for m in range(M)]).flatten(2), ist[l], cihaz) for l in SEVIYELER}

        def dice(oz_, a_l, a_S):
            with torch.autocast("cuda", dtype=torch.float16):
                genel = h.genel_ozellikler(goruntu, a_S)
                logit = h.coz(birlestir_seviyeli(h, oz_, a_l, genel))
            return V.dice_skoru(V.ayrik(torch.sigmoid(logit.float())), gercek_seg)[0].tolist()

        L = len(h.kapilar)
        yalniz = {}
        for S, m in CIFTLER:
            a_S = torch.zeros(1, M, device=cihaz)
            a_S[0, list(S)] = 1
            a_Sm = a_S.clone()
            a_Sm[0, m] = 1
            a_l = [a_Sm if l in SEVIYELER else a_S for l in range(L)]
            if S not in yalniz:
                yalniz[S] = dice(oz, [a_S] * L, a_S)
            oz_hat = [list(t) for t in oz]
            for l in SEVIYELER:
                t, _ = tahmin_et(modeller, l, fn[l], S, m, cihaz)
                C = oz[m][l].shape[1]
                kenar = oz[m][l].shape[-1]
                f_hat = t * ist[l]["std"][m].to(cihaz)[:, None] + ist[l]["ort"][m].to(cihaz)[:, None]
                oz_hat[m][l] = f_hat.view(1, C, kenar, kenar, kenar).to(oz[m][l].dtype)
            d_hat = dice(oz_hat, a_l, a_S)
            d_tavan = dice(oz, a_l, a_S)
            for b, i in (("WT", 0), ("TC", 1), ("ET", 2)):
                satirlar.append(dict(cekim=c, hasta=o["hasta"][c], S=kume_ad(S), hedef=AD[V.SEKANSLAR[m]], k=len(S),
                                     bolge=b, yalniz_S=yalniz[S][i], S_arti_tahmin=d_hat[i], S_arti_gercek_s34=d_tavan[i]))
        if n % 10 == 0:
            print(f"{n}/{len(dogrulama)} · {(time.time() - t0) / n:.1f} sn/çekim", flush=True)
            with (cikti / "zar-cekim.csv").open("w", newline="", encoding="utf-8") as f:
                yaz = csv.DictWriter(f, list(satirlar[0]))
                yaz.writeheader()
                yaz.writerows(satirlar)
    with (cikti / "zar-cekim.csv").open("w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, list(satirlar[0]))
        yaz.writeheader()
        yaz.writerows(satirlar)
    print("Dice sondası tamam.", flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adim", choices=("onbellek", "egit", "olc", "zar"))
    p.add_argument("--paket", type=Path)
    p.add_argument("--hibrit", type=Path)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--seviye", type=int, choices=SEVIYELER)
    p.add_argument("--epoch", type=int, default=30)
    p.add_argument("--yigin", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--sinir", type=int, default=0, help="zar: ilk N doğrulama çekimi (0 = hepsi)")
    args = p.parse_args()
    return {"onbellek": onbellek, "egit": egit, "olc": olc, "zar": zar}[args.adim](args)


if __name__ == "__main__":
    sys.exit(main())
