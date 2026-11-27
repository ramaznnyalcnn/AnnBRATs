"""Aşama 2 modeli: düz 3B U-Net (instance norm + LeakyReLU, derin denetim) ve Dice + BCE kaybı.

Seviye i'de kanal taban·2^i (24 tabanla 24-48-96-192-384). Kodlayıcıda her seviye bir KonvBlok; ilk seviye dışında
ilk konvolüsyon adım 2 ile çözünürlüğü yarıya indirir (128 → 64 → 32 → 16 → 8). Çözücü her seviyede devrik
konvolüsyonla büyütür, atlama bağlantısıyla birleştirir ve bir KonvBlok uygular. Eğitimde çözücünün dört
seviyesinin de çıktısı döner (derin denetim); değerlendirmede yalnız tam çözünürlük.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class KonvBlok(nn.Module):
    """İki 3×3×3 konvolüsyon, her biri instance norm ve LeakyReLU(0,01) ile. artik=True: h = z + F(z)."""

    def __init__(self, giris, cikis, adim=1, artik=False):
        super().__init__()
        self.k1 = nn.Conv3d(giris, cikis, 3, adim, 1, bias=False)
        self.n1 = nn.InstanceNorm3d(cikis, affine=True)
        self.k2 = nn.Conv3d(cikis, cikis, 3, 1, 1, bias=False)
        self.n2 = nn.InstanceNorm3d(cikis, affine=True)
        self.etkin = nn.LeakyReLU(0.01, inplace=True)
        self.atla = None
        if artik:
            self.atla = (nn.Identity() if giris == cikis and adim == 1 else
                         nn.Sequential(nn.Conv3d(giris, cikis, 1, adim, bias=False), nn.InstanceNorm3d(cikis, affine=True)))

    def forward(self, x):
        y = self.etkin(self.n1(self.k1(x)))
        y = self.n2(self.k2(y))
        if self.atla is not None:
            y = y + self.atla(x)
        return self.etkin(y)


class UNet3B(nn.Module):
    def __init__(self, giris, taban=24, seviye=5, cikis=3, artik=False):
        super().__init__()
        kanal = [taban * 2 ** i for i in range(seviye)]
        self.kodlayici = nn.ModuleList(
            KonvBlok(giris if i == 0 else kanal[i - 1], kanal[i], 1 if i == 0 else 2, artik) for i in range(seviye))
        self.yukari = nn.ModuleList(nn.ConvTranspose3d(kanal[i + 1], kanal[i], 2, 2, bias=False) for i in range(seviye - 1))
        self.cozucu = nn.ModuleList(KonvBlok(2 * kanal[i], kanal[i]) for i in range(seviye - 1))
        self.basliklar = nn.ModuleList(nn.Conv3d(kanal[i], cikis, 1) for i in range(seviye - 1))

    def forward(self, x):
        atlamalar = []
        for blok in self.kodlayici:
            x = blok(x)
            atlamalar.append(x)
        x = atlamalar.pop()
        ciktilar = []
        for i in reversed(range(len(self.cozucu))):
            x = self.cozucu[i](torch.cat((self.yukari[i](x), atlamalar[i]), 1))
            if self.training or i == 0:
                ciktilar.append(self.basliklar[i](x))
        # Eğitimde [tam, 1/2, 1/4, 1/8] çözünürlük; değerlendirmede yalnız tam çözünürlüklü logit.
        return ciktilar[::-1] if self.training else ciktilar[-1]


def dice_bce(logit, hedef):
    """L = L_Dice + L_BCE. Dice yığın ve uzay üzerinden, bölge başına (WT, TC, ET):
    L_Dice = 1 − ort_k (2 Σ p·g + 1) / (Σ p + Σ g + 1); p sigmoid olasılığı, g hedef, +1 boş bölgede kararlılık için."""
    logit = logit.float()
    p = torch.sigmoid(logit)
    eksen = (0, *range(2, logit.ndim))
    kesisim = (p * hedef).sum(eksen)
    toplam = p.sum(eksen) + hedef.sum(eksen)
    dice = 1 - (2 * kesisim + 1) / (toplam + 1)
    return dice.mean() + F.binary_cross_entropy_with_logits(logit, hedef)


def derin_kayip(ciktilar, hedef):
    """L_toplam = Σ_k w_k L(ŷ_k, y_k), w_k ∝ 2^−k ve Σ w_k = 1. y_k hedefin 2^k ortalama havuzlaması
    (yumuşak hedef: hücredeki bölge payı)."""
    w = [2.0 ** -k for k in range(len(ciktilar))]
    toplam_w = sum(w)
    kayip = 0
    for k, (cikti, wk) in enumerate(zip(ciktilar, w)):
        h = hedef if k == 0 else F.avg_pool3d(hedef, 2 ** k)
        kayip = kayip + wk / toplam_w * dice_bce(cikti, h)
    return kayip


def parametre_sayisi(model):
    return sum(p.numel() for p in model.parameters())
