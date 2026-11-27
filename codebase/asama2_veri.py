"""Aşama 2 veri katmanı: paket okuma, iki modelin karışımı, rastgele gizleme, giriş kanalları, artırma,
Dice ve sızıntı testleri.

Kanallar (her biri 128³):
  B           4 görüntü (gizli sekans 0) + 4 erişilebilirlik (açık 1, gizli 0)                 →  8
  B-mu        + 4 μ   (açık: gerçek bölgesel ortalama, gizli: Aşama 1 tahmini)
              + 4 μ geçerliliği (μ bilgi taşıyorsa 1; bırakılmış ya da geçersiz hücrede 0)    → 16
  B-mu-sigma  + 4 σ   (açık: 0, gizli: Aşama 1 belirsizliği)                                 → 20
Geçerlilik kanalı gerekli: z-skorlu görüntüde μ = 0 "beyin ortalaması" demektir; "bilgi yok" ile karışmasın.
B-mu-sigma bu ayrımı σ = 0'dan çıkarabilirdi, B-mu çıkaramazdı; kanal iki modeli eşit bilgilendirir.
Gizli sekansın görüntüsü yükleyicide hiç okunmaz; sızıntı ancak paket ya da etiket yoluyla olabilir ve
bunlar sizinti_testleri ile denetlenir.
"""
import json
import os
import random
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

SEKANSLAR = ("t1n", "t1c", "t2w", "t2f")
GIZLI_SAYISI_OLASILIGI = (0.10, 0.30, 0.30, 0.30)  # 0, 1, 2, 3 sekans gizli
MU_BIRAKMA = 0.20  # eğitimde gizli sekansların μ/σ'sının sıfırlanma olasılığı (örnek başına)
KANAL = {"B": 8, "B-mu": 16, "B-mu-sigma": 20}
BOY = 128
# Yükleyici işçileri fork ile başlar: Aşama 1 ortamı (defter hücrelerinin sözlüğü) modül nesneleri taşır ve
# pickle edilemez. Python 3.14'te Linux varsayılanı forkserver oldu; açıkça seçilmezse işçiler açılamaz.
ISCI_BAGLAMI = "fork"
# Değerlendirmedeki 15 açık sekans alt kümesi; gizli = tümleyeni.
ACIK_KUMELER = [k for n in range(1, len(SEKANSLAR) + 1) for k in combinations(SEKANSLAR, n)]


def tumleyen(acik):
    return tuple(s for s in SEKANSLAR if s not in acik)


def bit_maskesi(acik):
    return "".join("1" if s in acik else "0" for s in SEKANSLAR)


# ---------------------------------------------------------------------------------------------- gizleme
def gizleme_sec(cekim, epoch, tohum):
    """Gizlenecek sekanslar. Önce sayı k ~ (%10, %30, %30, %30), sonra k sekans eşit olasılıkla.

    Yalnız (tohum, epoch, çekim) belirler: üç model, işçi sayısı ve sürdürme aynı gizlemeyi üretir.
    random.Random metin tohumunu SHA-512 ile işler; PYTHONHASHSEED'den etkilenmez.
    """
    rng = random.Random(f"gizleme/{tohum}/{epoch}/{cekim}")
    k = rng.choices(range(len(SEKANSLAR)), weights=GIZLI_SAYISI_OLASILIGI)[0]
    secilen = set(rng.sample(SEKANSLAR, k))
    return tuple(s for s in SEKANSLAR if s in secilen)


def mu_birakilsin_mi(cekim, epoch, tohum):
    return random.Random(f"birakma/{tohum}/{epoch}/{cekim}").random() < MU_BIRAKMA


# ---------------------------------------------------------------------------------------------- paket
class Paket:
    """asama2_paket.py çıktısı. Yalnız tamamlanmış paket (manifestte çekim listesi olan) açılır.
    Çekim dosyaları <kök>/cekimler altında ya da (Kaggle'a düz yüklenmiş pakette) doğrudan kökte olabilir."""

    def __init__(self, kok):
        self.kok = Path(kok)
        metin = (self.kok / "manifest.json").read_text(encoding="utf-8")
        self.manifest = json.loads(metin)
        if "cekimler" not in self.manifest:
            raise ValueError(f"{self.kok}: paket üretimi tamamlanmamış (manifestte çekim listesi yok).")
        self.sha = {ad: v["sha256"] for ad, v in self.manifest["checkpoint"].items()}
        # Eğitim ve değerlendirme kayıtları hangi pakete ait olduklarını bu özetle taşır.
        self.ozet = self.manifest["veri_bolme_ozeti"][:12] + "-" + "-".join(v[:8] for v in self.sha.values())
        self.olcek = self.manifest["hucre_voksel"]
        self.cekim_dizini = self.kok / "cekimler" if (self.kok / "cekimler").is_dir() else self.kok

    def cekimler(self, bolum):
        return sorted(c for c, v in self.manifest["cekimler"].items() if v["bolum"] == bolum)

    def oku(self, cekim):
        k = torch.load(self.cekim_dizini / f"{cekim}.pt", map_location="cpu", weights_only=True)
        if k["cekim"] != cekim or k["bicim"] != self.manifest["bicim"]:
            raise ValueError(f"Paket dosyası beklenen çekime ya da biçime ait değil: {cekim}")
        if any(self.sha.get(ad) != s for ad, s in k["checkpoint"].items()):
            raise ValueError(f"{cekim}: paket dosyası manifestteki checkpoint'lerle üretilmemiş.")
        return k


def birlesik_tahmin(kayit, gizli, kaynak="ortalama"):
    """Bir görünümün gizli hedefleri için (μ, σ, geçerli), 32³.

    kaynak="ortalama": kayıttaki bütün modellerin eşit ağırlıklı Gauss karışımı
        μ̄ = ort(μ_m),  σ̄² = ort(σ_m²) + ort((μ_m − μ̄)²)
    Eğitim çekiminde tek model (karşı yarı) olduğu için bu, o modelin kendisidir.
    kaynak="F-A"/"F-B": tek model (yalnız doğrulama/testte; tek model–ortalama karşılaştırması için).
    """
    adlar = kayit["kaynak"] if kaynak == "ortalama" else [kaynak]
    if not set(adlar) <= set(kayit["kaynak"]):
        raise ValueError(f"{kayit['cekim']}: {kaynak} tahmini pakette yok (kaynak {kayit['kaynak']}).")
    parca = [kayit["tahminler"][ad]["+".join(gizli)] for ad in adlar]
    mu = torch.stack([p["mu"].float() for p in parca])
    var = torch.stack([p["sigma"].float() ** 2 for p in parca])
    mu_bar = mu.mean(0)
    var_bar = var.mean(0) + ((mu - mu_bar) ** 2).mean(0)
    gecerli = torch.stack([p["gecerli"] for p in parca]).all(0)
    return mu_bar, var_bar.sqrt(), gecerli


def kaba_haritalar(kayit, gizli, kaynak="ortalama", gizli_kayit=None):
    """4 kanallı μ, σ ve μ geçerliliği, 32³. gizli_kayit verilirse gizli sekansların μ/σ'sı o kayıttan alınır
    (karıştırma testi: başka hastanın tahmini)."""
    g = kayit["acik_ortalama"].shape[-1]
    mu, sigma = torch.zeros(len(SEKANSLAR), g, g, g), torch.zeros(len(SEKANSLAR), g, g, g)
    gecerli = torch.zeros(len(SEKANSLAR), g, g, g, dtype=torch.bool)
    for i, s in enumerate(SEKANSLAR):
        if s not in gizli:
            gecerli[i] = kayit["acik_gecerli"][i]
            mu[i] = torch.where(gecerli[i], kayit["acik_ortalama"][i].float(), 0)
    if gizli:
        m, sg, gec = birlesik_tahmin(gizli_kayit or kayit, gizli, kaynak)
        for j, s in enumerate(gizli):
            i = SEKANSLAR.index(s)
            gecerli[i] = gec
            mu[i], sigma[i] = torch.where(gec, m[j], 0), torch.where(gec, sg[j], 0)
    return mu, sigma, gecerli


def buyut(t, olcek):
    """32³ → 128³ en yakın komşu: her hücre 4×4×4 vokselde aynı değeri alır."""
    for eksen in (-3, -2, -1):
        t = t.repeat_interleave(olcek, dim=eksen)
    return t


def bolgeler(seg):
    """BraTS etiketi (0 arka plan, 1 nekroz, 2 ödem, 3 ET) → WT, TC, ET bölgeleri, kanal ekseni 1. sırada."""
    return torch.stack((seg > 0, (seg == 1) | (seg == 3), seg == 3), dim=-4).float()


# ---------------------------------------------------------------------------------------------- veri kümesi
KIPLER = ("normal", "kahin", "sigma0")


class Asama2Veri(torch.utils.data.Dataset):
    """İstek (çekim, gizli, bırak[, μ çekimi]) → örnek. Görünümü çağıran seçer; veri kümesi rastgelelik içermez.

    kip yalnız değerlendirme ablasyonları içindir; eğitim her zaman "normal" kullanır:
      kahin   gizli sekansın μ'sü Aşama 1 tahmini yerine gerçek bölgesel ortalama, σ = 0 (Aşama 1 kusursuz olsaydı)
      sigma0  μ Aşama 1 tahmini, σ = 0 (model σ'yı kullanıyor mu)
    """

    def __init__(self, o, paket, kaynak="ortalama", seg_oku=True, kip="normal"):
        if kip not in KIPLER:
            raise ValueError(f"Bilinmeyen kip: {kip}")
        self.o, self.paket, self.kaynak, self.seg_oku, self.kip = o, paket, kaynak, seg_oku, kip

    def __getitem__(self, istek):
        cekim, gizli, birak, *ek = istek
        gizli = tuple(gizli)
        if not set(gizli) <= set(SEKANSLAR) or len(gizli) == len(SEKANSLAR):
            raise ValueError(f"Geçersiz gizleme: {gizli}")
        x = torch.zeros(len(SEKANSLAR), BOY, BOY, BOY)
        for i, s in enumerate(SEKANSLAR):
            if s not in gizli:  # gizli sekansın dosyası okunmaz
                x[i] = self.o["normalize_sekans"](cekim, s)[0][0, 0]
        kayit = self.paket.oku(cekim)
        gizli_kayit = self.paket.oku(ek[0]) if ek and ek[0] != cekim else None
        mu, sigma, gecerli = kaba_haritalar(kayit, gizli, self.kaynak, gizli_kayit)
        if self.kip == "kahin":
            for s in gizli:
                i = SEKANSLAR.index(s)
                gecerli[i] = kayit["acik_gecerli"][i]
                mu[i] = torch.where(gecerli[i], kayit["acik_ortalama"][i].float(), 0)
            sigma.zero_()
        elif self.kip == "sigma0":
            sigma.zero_()
        if birak:
            for s in gizli:
                i = SEKANSLAR.index(s)
                mu[i], sigma[i], gecerli[i] = 0, 0, False
        ornek = dict(goruntu=x, mu=mu.half(), sigma=sigma.half(), mu_gecerli=gecerli,
                     acik=torch.tensor([s not in gizli for s in SEKANSLAR]), cekim=cekim, gizli="+".join(gizli))
        if self.seg_oku:
            ornek["seg"] = self.o["hacim"](cekim, "seg")[0, 0]
        return ornek


def girdi_kur(yigin, model_turu, cihaz, artirma=None, uretec=None):
    """Yükleyici yığını → (giriş tensörü, hedef bölgeler ya da None), cihazda."""
    x = yigin["goruntu"].to(cihaz, non_blocking=True)
    olcek = BOY // yigin["mu"].shape[-1]
    mu = buyut(yigin["mu"].to(cihaz, non_blocking=True).float(), olcek)
    sigma = buyut(yigin["sigma"].to(cihaz, non_blocking=True).float(), olcek)
    gecerli = buyut(yigin["mu_gecerli"].to(cihaz, non_blocking=True).float(), olcek)
    acik = yigin["acik"].to(cihaz)
    hedef = bolgeler(yigin["seg"].to(cihaz, non_blocking=True)) if "seg" in yigin else None
    if artirma is not None:
        x, mu, sigma, gecerli, hedef = artirma(x, mu, sigma, gecerli, hedef, acik, uretec)
    erisim = acik.float()[:, :, None, None, None].expand(-1, -1, *x.shape[2:])
    parca = [x, erisim]
    if model_turu in ("B-mu", "B-mu-sigma"):
        parca += [mu, gecerli]
    if model_turu == "B-mu-sigma":
        parca.append(sigma)
    return torch.cat(parca, 1), hedef


# ---------------------------------------------------------------------------------------------- artırma
class Artirma:
    """Yalnız eğitimde, GPU'da, yığın düzeyinde. Uzaysal dönüşüm görüntü, μ, σ, μ geçerliliği ve hedefe tek ızgarayla;
    yoğunluk değişimi yalnız açık sekanslara ve onların μ'süne (μ açık sekansın bölgesel ortalaması olduğu için
    a·x + b dönüşümü ortalamaya da aynen geçer)."""

    def __init__(self, ayna=0.5, uzay=0.3, derece=15.0, olcek=0.15, yogunluk=0.10):
        self.ayna, self.uzay, self.derece, self.olcek, self.yogunluk = ayna, uzay, derece, olcek, yogunluk

    def __call__(self, x, mu, sigma, gecerli, hedef, acik, uretec=None):
        def r(*boyut):
            return torch.rand(*boyut, generator=uretec)

        n, cihaz = x.shape[0], x.device
        x, mu, sigma = x.clone(), mu.clone(), sigma.clone()
        # Yoğunluk: açık kanallarda, beyin içinde (x ≠ 0) a·x + b.
        a = (1 + self.yogunluk * (2 * r(n, len(SEKANSLAR)) - 1)).to(cihaz)
        b = (self.yogunluk * (2 * r(n, len(SEKANSLAR)) - 1)).to(cihaz)
        sec = acik[:, :, None, None, None]
        a5, b5 = a[:, :, None, None, None], b[:, :, None, None, None]
        x = torch.where(sec & (x != 0), a5 * x + b5, x)
        mu = torch.where(sec & (gecerli > 0), a5 * mu + b5, mu)

        # Uzaysal: tek bir afin ızgara (döndürme, ölçek) + ayna, bütün kanallara birlikte.
        ust = [x, mu, sigma, gecerli] + ([hedef] if hedef is not None else [])
        boylar = [t.shape[1] for t in ust]
        y = torch.cat(ust, 1)
        teta = torch.eye(3, 4).repeat(n, 1, 1)
        donusum = False
        for i in range(n):
            if r(()) < self.uzay:
                aci = torch.deg2rad((2 * r(3) - 1) * self.derece)
                c, s = aci.cos().tolist(), aci.sin().tolist()
                rx = torch.tensor([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
                ry = torch.tensor([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
                rz = torch.tensor([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
                teta[i, :, :3] = (rx @ ry @ rz) / (1 + self.olcek * (2 * r(()) - 1))
                donusum = True
            for eksen in range(3):  # affine_grid sırası (x, y, z) = (W, H, D)
                if r(()) < self.ayna:
                    teta[i, :, eksen] *= -1
                    donusum = True
        if donusum:
            izgara = F.affine_grid(teta.to(cihaz, y.dtype), list(y.shape), align_corners=False)
            y = F.grid_sample(y, izgara, mode="bilinear", padding_mode="zeros", align_corners=False)
        parcalar = list(torch.split(y, boylar, 1))
        x, mu, sigma, gecerli = parcalar[:4]
        hedef = parcalar[4] if hedef is not None else None
        return x, mu, sigma, gecerli, hedef


# ---------------------------------------------------------------------------------------------- ölçüm
def ayrik(p, esik=0.5):
    """Olasılık (n, 3, ...) → iç içe ikili bölgeler: ET ⊆ TC ⊆ WT. esik tek sayı ya da (τ_WT, τ_TC, τ_ET)."""
    t = tuple(esik) if isinstance(esik, (tuple, list)) else (esik,) * 3
    wt = p[:, 0] > t[0]
    tc = (p[:, 1] > t[1]) & wt
    et = (p[:, 2] > t[2]) & tc
    return torch.stack((wt, tc, et), 1)


def dice_skoru(tahmin, gercek):
    """İkili (n, 3, ...) → (n, 3). İkisi de boşsa Dice 1 (BraTS kuralı)."""
    eksen = tuple(range(2, tahmin.ndim))
    kesisim = (tahmin & gercek).sum(eksen).float()
    toplam = (tahmin.sum(eksen) + gercek.sum(eksen)).float()
    return torch.where(toplam == 0, torch.ones_like(toplam), 2 * kesisim / toplam.clamp_min(1))


AYNA_BIRLESIMLERI = [(), (4,), (3,), (2,), (3, 4), (2, 4), (2, 3), (2, 3, 4)]


@torch.no_grad()
def tta_tahmin(model, x, tta=8):
    """p̄ = (1/|F|) Σ_f f⁻¹(σ_s(model(f(x)))): ilk `tta` ayna birleşiminin olasılık ortalaması."""
    p = 0
    for eksen in AYNA_BIRLESIMLERI[:tta]:
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            y = model(x.flip(eksen) if eksen else x)
        y = torch.sigmoid(y.float())
        p = p + (y.flip(eksen) if eksen else y)
    return p / min(tta, len(AYNA_BIRLESIMLERI))


# ---------------------------------------------------------------------------------------------- sızıntı testleri
def sizinti_testleri(o, paket, ornek_sayisi=4):
    """Eğitimden önce çalışır; biri tutmazsa AssertionError. Dönen liste rapora yazılır."""
    sonuc = []
    man, bolum, hasta = paket.manifest, o["bolum"], o["hasta"]

    # S1 · Bölmeler hasta düzeyinde ayrık ve paket Aşama 1'in bölmesiyle aynı.
    if man["veri_bolme_ozeti"] != o["veri_bolme_imzasi"]():
        raise AssertionError("S1: paket başka bir veri bölmesine ait.")
    kisiler = {b: {hasta[c] for c in man["cekimler"] if bolum[c] == b} for b in ("egitim", "dogrulama", "test")}
    if kisiler["egitim"] & kisiler["dogrulama"] or kisiler["egitim"] & kisiler["test"] or kisiler["dogrulama"] & kisiler["test"]:
        raise AssertionError("S1: bir hasta iki bölmede.")
    if any(v["bolum"] != bolum[c] for c, v in man["cekimler"].items()):
        raise AssertionError("S1: paketteki bölüm etiketi Aşama 1 bölmesiyle uyuşmuyor.")
    sonuc.append("S1 bölmeler ayrık")

    # S2 · Eğitim çekimi tek ve karşı yarının modelinden; doğrulama/test iki modelden.
    gordu = {ad: set(v) for ad, v in man["egitim_cekimleri"].items()}
    for c, v in man["cekimler"].items():
        if bolum[c] == "egitim":
            if len(v["kaynak"]) != 1 or c in gordu[v["kaynak"][0]] or not any(c in g for g in gordu.values()):
                raise AssertionError(f"S2: {c} karşı yarıdan tahmin almıyor ({v['kaynak']}).")
        elif sorted(v["kaynak"]) != ["F-A", "F-B"] or any(c in g for g in gordu.values()):
            raise AssertionError(f"S2: {c} için kaynak hatalı ya da modeller bu çekimi görmüş.")
    sonuc.append("S2 çapraz kaynak")

    # S3 · Gizli kanal: görüntü ve erişilebilirlik 0; μ/σ paketteki o görünümün tahmini.
    veri = Asama2Veri(o, paket, seg_oku=False)
    for c in paket.cekimler("egitim")[:ornek_sayisi]:
        gizli = ("t1c", "t2f")
        ornek = veri[(c, gizli, False)]
        kayit = paket.oku(c)
        p = kayit["tahminler"][kayit["kaynak"][0]]["t1c+t2f"]
        for j, s in enumerate(gizli):
            i = SEKANSLAR.index(s)
            beklenen = torch.where(p["gecerli"], p["mu"][j].float(), 0).half()
            if ornek["goruntu"][i].any() or ornek["acik"][i] or not torch.equal(ornek["mu"][i], beklenen):
                raise AssertionError(f"S3: {c}/{s} gizli kanalı beklenen gibi değil.")
            if not torch.equal(ornek["mu_gecerli"][i], p["gecerli"]):
                raise AssertionError(f"S3: {c}/{s} μ geçerliliği paketteki geçerli maskesi değil.")
        for s in ("t1n", "t2w"):
            i = SEKANSLAR.index(s)
            if not torch.equal(ornek["mu_gecerli"][i], kayit["acik_gecerli"][i]):
                raise AssertionError(f"S3: {c}/{s} açık sekansın μ geçerliliği yanlış.")
        if not all(ornek["goruntu"][SEKANSLAR.index(s)].any() for s in ("t1n", "t2w")):
            raise AssertionError(f"S3: {c} açık kanallar boş.")
        birakilmis = veri[(c, gizli, True)]
        if birakilmis["mu"][[1, 3]].any() or birakilmis["sigma"].any() or birakilmis["mu_gecerli"][[1, 3]].any():
            raise AssertionError("S3: μ bırakma gizli kanalları sıfırlamıyor.")
        if not torch.equal(birakilmis["mu_gecerli"][[0, 2]], ornek["mu_gecerli"][[0, 2]]):
            raise AssertionError("S3: μ bırakma açık sekansların geçerliliğine dokunmuş.")
    sonuc.append("S3 gizli kanallar")

    # S4 · Artırma: aynı uzaysal dönüşüm her kanala. Görüntü, μ, σ ve hedefe aynı hacim konur; çıkışlar eşit olmalı.
    uretec = torch.Generator().manual_seed(0)
    art = Artirma(uzay=1.0, yogunluk=0.0)
    seg = (torch.rand(2, 1, 16, 16, 16, generator=uretec) * 4).floor().to(torch.uint8)
    seg = F.interpolate(seg.float(), size=(BOY,) * 3, mode="nearest").to(torch.uint8)[:, 0]
    h = bolgeler(seg)
    ayni = h[:, :1].repeat(1, 4, 1, 1, 1)
    acik = torch.ones(2, 4, dtype=torch.bool)
    x2, mu2, s2, g2, h2 = art(ayni.clone(), ayni.clone(), ayni.clone(), ayni.clone(), h.clone(), acik, uretec)
    if not (torch.equal(x2, mu2) and torch.equal(x2, s2) and torch.equal(x2, g2) and torch.allclose(x2[:, 0], h2[:, 0])):
        raise AssertionError("S4: uzaysal artırma kanallara farklı uygulanıyor.")
    if torch.equal(x2, ayni):
        raise AssertionError("S4: artırma hiçbir şey değiştirmedi.")
    sonuc.append("S4 artırma hizası")

    # S5 · Test etiketleri son değerlendirmeden önce kilitli.
    test = paket.cekimler("test")
    if test and os.getenv("ASAMA1_SON_DEGERLENDIRME") != "1":
        try:
            o["hacim"](test[0], "seg")
        except PermissionError:
            pass
        else:
            raise AssertionError("S5: test maskesi kilitli değil.")
        sonuc.append("S5 test kilidi")

    # S6 · Gizleme dağılımı ve belirlenimcilik.
    sayac = [0] * len(SEKANSLAR)
    for i in range(20000):
        sayac[len(gizleme_sec(f"c{i}", 1, 0))] += 1
    oranlar = [v / 20000 for v in sayac]
    if any(abs(a - b) > 0.015 for a, b in zip(oranlar, GIZLI_SAYISI_OLASILIGI)):
        raise AssertionError(f"S6: gizleme dağılımı beklenenden farklı: {oranlar}")
    if gizleme_sec("x", 3, 42) != gizleme_sec("x", 3, 42):
        raise AssertionError("S6: gizleme belirlenimci değil.")
    sonuc.append("S6 gizleme " + "/".join(f"{v:.3f}" for v in oranlar))
    return sonuc
