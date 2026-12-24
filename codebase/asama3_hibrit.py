"""Aşama 3 hibrit model (U-Hibrit): dört sekans uzmanının kodlayıcıları + ortak çözücü.

Yapı (bkz. docs/asama3-hibrit-tasarim.md):
  - Kodlayıcı_m: uzman m'nin (asama3_uzman.py) kodlayıcısı. İlk konvolüsyon, uzmanın 8 kanallı girişinden yalnız
    [görüntü_m, erişim_m] kanallarına indirgenir; erişim kanalı uzmandaki gibi sabit 1'dir. Böylece kodlayıcı,
    uzmanın gördüğünün birebir aynısını görür.
  - Her seviyede birleştirme: maskeli ortalama F = Σ a_m F_m / max(Σ a_m, 1), ardından erişim kapısı
    F ← F · (1 + tanh(MLP([GAP(F); a]))) (son katman sıfırdan: başta kapı yok).
  - Darboğazda sekanslar arası ilişki: tanımlayıcılar arasında maskeli dikkat, γ = 0 ile başlayan artık.
  - Çözücü: B-devam'ın çözücüsü (yukarı örnekleme, çözücü blokları, derin gözetim başlıkları).
  - genel=True ise B-devam'ın 8 kanallı kodlayıcısı da 5. kol olur: eldeki sekansların hepsini birlikte görür
    (Aşama 2 girişi: maskeli görüntüler + erişim kanalları) ve ortalamaya her zaman açık bir üye olarak girer:
    F = (Σ a_m F_m + F_B) / (Σ a_m + 1). Yardımcı kayıp yalnız uzman kollarıyla (B'siz) hesaplanır.

Kayıp: L = L_seg(birleşik) + λ_yrd · L_seg(yardımcı: örnek başına rastgele bir açık sekans tek başına)
          + λ_et · Tversky_ET(α, β) + λ_tut · BCE(birleşik, sg(4 sekanslı tahmin))  [tut_aralik adımda bir]
L_seg, Aşama 2'nin derin gözetimli Dice + BCE'si. Eğitimde hastanın dört sekansı da okunur; modele giden giriş
gizleme ile maskelenir. Gizli sekansların görüntüsü yalnız gradyansız öğretmen geçişinde (4 sekanslı) kullanılır.

Eğitim: ilk `isinma` epoch kodlayıcılar donuk; sonra kodlayıcı lr = lr · kod_carpan. Poly lr, sabır, sürdürme
Aşama 2 ile aynı mantıkta. Gizleme dağılımı Aşama 2'ninki; doğrulama görünümleri de (tohum + 1) aynı.

  python asama3_hibrit.py --paket P --cikti D --kodlayicilar U1 U4 U2 U3 --cozucu B-devam/en_iyi.pt
  (--kodlayicilar sırası SEKANSLAR sırasıdır: t1n t1c t2w t2f)
"""
import argparse
import copy
import csv
import json
import random
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import asama2_veri as V
from asama2_egitim import atomik_kaydet, yukleyici
from asama2_model import UNet3B, derin_kayip, parametre_sayisi
from asama2_paket import asama1_ortami

AYAR = dict(taban=24, seviye=5, yigin=2, epoch=100, sabir=10, en_az_epoch=20, lr=2e-3, kod_carpan=0.25, isinma=3,
            momentum=0.99, wd=3e-5, kirpma=12.0, tohum=42, lam_yrd=1.0, lam_et=0.2, lam_tut=0.2, tversky_a=0.3,
            tversky_b=0.7, tut_aralik=2, genel=False, capraz=[], capraz_bas=4, kod_donuk=False, bellek_tasarrufu=False, isci=3, egitim_olcum=64, kayit_adim=100)
DURMA_AYARLARI = {"sabir", "en_az_epoch", "isci", "kayit_adim", "bellek_tasarrufu"}
M = len(V.SEKANSLAR)

_dur = False


def _sinyal(*_):
    global _dur
    _dur = True


# ---------------------------------------------------------------------------------------------- model
class Kapi(nn.Module):
    """F ← F · (1 + tanh(W2 ReLU(W1 [GAP(F); a]))); W2 sıfırdan, yani başlangıçta birim."""

    def __init__(self, kanal):
        super().__init__()
        self.w1 = nn.Linear(kanal + M, max(kanal // 4, 8))
        self.w2 = nn.Linear(max(kanal // 4, 8), kanal)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, f, a):
        g = self.w2(F.relu(self.w1(torch.cat((f.float().mean((2, 3, 4)), a), 1))))
        return f * (1 + torch.tanh(g))[:, :, None, None, None].to(f.dtype)


class Iliski(nn.Module):
    """Darboğaz: sekans tanımlayıcıları (GAP) arasında yalnız açık sekanslar üzerinden dikkat; sonuç kanal
    vektörü olarak, γ = 0 ile başlayan artıkla eklenir."""

    def __init__(self, kanal):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(kanal, kanal) for _ in range(3))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, fused, ozellik, a):
        d = torch.stack([f.float().mean((2, 3, 4)) if f is not None else
                         torch.zeros(fused.shape[:2], device=fused.device) for f in ozellik], 1)  # (n, M, C)
        skor = self.q(d) @ self.k(d).transpose(1, 2) / d.shape[-1] ** 0.5
        skor = skor.masked_fill(a[:, None, :] == 0, float("-inf"))
        dikkat = torch.softmax(skor, -1).nan_to_num(0)
        cikti = dikkat @ self.v(d)  # (n, M, C)
        r = (cikti * a[:, :, None]).sum(1) / a.sum(1, keepdim=True).clamp_min(1)
        return fused + (self.gamma * r)[:, :, None, None, None].to(fused.dtype)


class CaprazDikkat(nn.Module):
    """Sekanslar arası uzamsal çapraz dikkat, ortalamadan ÖNCE (bir seviyede).

    Her sekansın kendi Q/K/V/O projeksiyonu vardır. Sekans m'nin her konumu (sorgu), yalnız DİĞER açık sekansların
    bütün konumlarına bakar (anahtar/değer); kendi sekansına bakmaz. Böylece Δ_m "öteki sekanslar m'nin bu konumu
    hakkında ne söylüyor" bilgisidir. F_m ← F_m + O_m(Δ_m); O_m sıfırdan başladığı için başlangıçta model değişmez.
    Başka açık sekansı olmayan sorgu için Δ = 0. Konum gömmesi öğrenilir ve Q ile K'ye eklenir.
    """

    def __init__(self, kanal, boyut, bas=4):
        super().__init__()
        ic = max(bas * 16, (kanal // 2) // bas * bas)
        self.bas, self.ic = bas, ic
        self.q, self.k, self.v = (nn.ModuleList(nn.Linear(kanal, ic) for _ in range(M)) for _ in range(3))
        self.o = nn.ModuleList(nn.Linear(ic, kanal) for _ in range(M))
        for o in self.o:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)
        self.konum = nn.Parameter(torch.randn(1, boyut ** 3, ic) * 0.02)
        self.son_dikkat = None  # dikkat_kaydet True ise: {sorgu m: (n, bas, N, L) ağırlıklar, anahtar sırası}
        self.dikkat_kaydet = False

    def _bol(self, x):
        n, N, _ = x.shape
        return x.view(n, N, self.bas, self.ic // self.bas).transpose(1, 2)

    def forward(self, ozellik, a):
        """ozellik: M uzunlukta liste, her biri (n, C, S, S, S) ya da None. Yeni liste döner (girdi değişmez)."""
        var = [m for m in range(M) if ozellik[m] is not None]
        if len(var) < 2:
            return list(ozellik)
        ref = ozellik[var[0]]
        n, C, S = ref.shape[0], ref.shape[1], ref.shape[2]
        N = S ** 3
        t = {m: ozellik[m].flatten(2).transpose(1, 2).float() for m in var}  # (n, N, C)
        q = {m: self._bol(self.q[m](t[m]) + self.konum) for m in var}
        k = {m: self._bol(self.k[m](t[m]) + self.konum) for m in var}
        v = {m: self._bol(self.v[m](t[m])) for m in var}
        yeni = list(ozellik)
        self.son_dikkat = {} if self.dikkat_kaydet else None
        for m in var:
            digerleri = [j for j in var if j != m]
            K = torch.cat([k[j] for j in digerleri], 2)
            Vv = torch.cat([v[j] for j in digerleri], 2)
            izin = torch.cat([a[:, j, None].expand(n, N) for j in digerleri], 1) > 0  # (n, L)
            gecerli = izin.any(1) & (a[:, m] > 0)  # sorgu sekansı açık ve bakacak başka açık sekans var
            izin = izin | ~izin.any(1, keepdim=True)  # hiç anahtarı olmayan satırda NaN olmasın (çıktı zaten 0'lanır)
            maske = izin[:, None, None, :]
            if self.dikkat_kaydet:
                skor = (q[m] @ K.transpose(-1, -2)) / (self.ic // self.bas) ** 0.5
                w = torch.softmax(skor.masked_fill(~maske, float("-inf")), -1)
                self.son_dikkat[m] = (w.detach().cpu(), digerleri)
                d = w @ Vv
            else:
                d = F.scaled_dot_product_attention(q[m], K, Vv, attn_mask=maske)
            d = self.o[m](d.transpose(1, 2).reshape(n, N, self.ic))  # (n, N, C)
            d = d * gecerli[:, None, None].to(d.dtype)
            yeni[m] = ozellik[m] + d.transpose(1, 2).reshape(n, C, S, S, S).to(ozellik[m].dtype)
        return yeni


def sekans_kodlayicisi(uzman, m):
    """Uzmanın kodlayıcısı; ilk konvolüsyon 8 kanaldan [görüntü_m, erişim_m] kanallarına indirgenir."""
    kod = copy.deepcopy(uzman.kodlayici)
    eski = kod[0].k1
    yeni = nn.Conv3d(2, eski.out_channels, eski.kernel_size, eski.stride, eski.padding, bias=False)
    with torch.no_grad():
        yeni.weight.copy_(eski.weight[:, [m, M + m]])
    kod[0].k1 = yeni
    return kod


class UHibrit(nn.Module):
    def __init__(self, uzmanlar, cozucu_model, genel=False, capraz=(), capraz_bas=4, boyut=128):
        super().__init__()
        self.kodlayicilar = nn.ModuleList(sekans_kodlayicisi(u, m) for m, u in enumerate(uzmanlar))
        self.genel_kod = copy.deepcopy(cozucu_model.kodlayici) if genel else None
        self.yukari, self.cozucu = cozucu_model.yukari, cozucu_model.cozucu
        self.basliklar = cozucu_model.basliklar
        kanal = [b.k1.out_channels for b in self.kodlayicilar[0]]
        self.kapilar = nn.ModuleList(Kapi(c) for c in kanal)
        self.iliski = Iliski(kanal[-1])
        # capraz: çapraz dikkat uygulanacak seviyeler (0 = tam çözünürlük). Seviye l'nin kenarı boyut / 2^l.
        self.capraz = nn.ModuleDict({str(l): CaprazDikkat(kanal[l], boyut // 2 ** l, capraz_bas) for l in capraz})
        self.bellek_tasarrufu = False

    def _kodla(self, kodlayici, x, grad):
        seviyeler = []
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            for blok in kodlayici:
                if self.bellek_tasarrufu and torch.is_grad_enabled() and self.training:
                    x = checkpoint(blok, x, use_reentrant=False)
                else:
                    x = blok(x)
                seviyeler.append(x)
        return seviyeler

    def ozellikler(self, goruntu, hangi, grad):
        """hangi: kodlayıcısı çalıştırılacak sekanslar. grad[m] False ise gradyansız. Dönen: M uzunlukta liste."""
        sonuc = [None] * M
        for m in hangi:
            x = torch.cat((goruntu[:, m:m + 1], torch.ones_like(goruntu[:, :1])), 1)
            sonuc[m] = self._kodla(self.kodlayicilar[m], x, grad[m])
        return sonuc

    def genel_ozellikler(self, goruntu, a, grad=True):
        """B kolu: Aşama 2 girişi (gizli sekanslar sıfır + erişim kanalları). genel kapalıysa None."""
        if self.genel_kod is None:
            return None
        a5 = a[:, :, None, None, None].to(goruntu.dtype)
        x = torch.cat((goruntu * a5, a5.expand(-1, -1, *goruntu.shape[2:])), 1)
        return self._kodla(self.genel_kod, x, grad)

    def birlestir(self, ozellik, a, genel=None):
        """Maskeli ortalama + kapı, her seviyede; darboğazda ilişki. a: (n, M) 0/1. genel: B kolunun seviyeleri
        (verilirse ortalamaya her zaman açık bir üye olarak girer)."""
        sayi = a.sum(1).clamp_min(1) if genel is None else a.sum(1) + 1
        seviye_sayisi = len(self.kapilar)
        birlesik = []
        for l in range(seviye_sayisi):
            seviye = [o[l] if o is not None else None for o in ozellik]
            if str(l) in self.capraz:
                seviye = self.capraz[str(l)](seviye, a)
            toplam = 0
            for m in range(M):
                if seviye[m] is not None:
                    toplam = toplam + seviye[m] * a[:, m, None, None, None, None].to(seviye[m].dtype)
            if genel is not None:
                toplam = toplam + genel[l]
            f = toplam / sayi[:, None, None, None, None].to(toplam.dtype)
            f = self.kapilar[l](f, a)
            if l == seviye_sayisi - 1:
                f = self.iliski(f, [o[l] if o is not None else None for o in ozellik], a)
            birlesik.append(f)
        return birlesik

    def coz(self, birlesik):
        atlamalar = list(birlesik)
        x = atlamalar.pop()
        ciktilar = []
        for i in reversed(range(len(self.cozucu))):
            x = self.cozucu[i](torch.cat((self.yukari[i](x), atlamalar[i]), 1))
            if self.training or i == 0:
                ciktilar.append(self.basliklar[i](x))
        return ciktilar[::-1] if self.training else ciktilar[-1]

    def forward(self, goruntu, a):
        hangi = [m for m in range(M) if a[:, m].any()]
        return self.coz(self.birlestir(self.ozellikler(goruntu, hangi, [True] * M), a,
                                       self.genel_ozellikler(goruntu, a)))


def uzman_yukle(yol, paket):
    k = torch.load(yol, map_location="cpu", weights_only=True)
    if k["ust"]["paket"] != paket.ozet or k["ust"]["model"] != "B":
        raise ValueError(f"{yol}: başka paket ya da B dışı model.")
    a = k["ust"]["ayar"]
    m = UNet3B(V.KANAL["B"], a["taban"], a["seviye"], artik=a["artik"])
    m.load_state_dict(k["model"])
    return m, dict(yol=str(Path(yol).resolve()), epoch=k["epoch"], uzman=k["ust"].get("uzman"))


def tversky_et(logit, hedef, a_, b_):
    p = torch.sigmoid(logit[:, 2].float())
    g = hedef[:, 2]
    tp, fp, fn = (p * g).sum(), (p * (1 - g)).sum(), ((1 - p) * g).sum()
    return 1 - (tp + 1) / (tp + a_ * fp + b_ * fn + 1)


@torch.no_grad()
def olc(model, veri, istekler, cihaz, isci):
    model.eval()
    skorlar = []
    for yigin in yukleyici(veri, istekler, 1, isci, cihaz):
        x, hedef = V.girdi_kur(yigin, "B", cihaz)
        a = yigin["acik"].to(cihaz).float()
        with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
            logit = model(x[:, :M], a)
        skorlar.append(V.dice_skoru(V.ayrik(torch.sigmoid(logit.float())), hedef > 0.5).cpu())
    return torch.cat(skorlar).mean(0).tolist()


# ---------------------------------------------------------------------------------------------- eğitim
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paket", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--kodlayicilar", type=Path, nargs=M, required=True,
                   help="t1n t1c t2w t2f uzmanları: klasör (içinde en_iyi.pt) ya da doğrudan .pt dosyası")
    p.add_argument("--cozucu", type=Path, required=True, help="Çözücünün alınacağı B en_iyi.pt")
    p.add_argument("--baslangic", type=Path, help="Ağırlıkları alınacak hibrit kaydı (ör. U-Hibrit-B/en_iyi.pt). "
                   "Yeni katmanlar (capraz) dışında bütün ağırlıklar birebir yüklenir.")
    p.add_argument("--ayar", default="{}")
    p.add_argument("--cihaz", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deneme", action="store_true", help="1 epoch, bölüm başına 2 çekim, işçisiz")
    args = p.parse_args()
    deneme = dict(epoch=1, en_az_epoch=0, isinma=0, isci=0, egitim_olcum=1, kayit_adim=1) if args.deneme else {}
    ayar = {**AYAR, **deneme, **json.loads(args.ayar)}
    if set(ayar) - set(AYAR):
        raise ValueError(f"Bilinmeyen ayar: {set(ayar) - set(AYAR)}")
    cikti = args.cikti.resolve()
    cikti.mkdir(parents=True, exist_ok=True)
    o = asama1_ortami(cikti / "asama1-ortami", args.cihaz, korumali=False)
    cihaz = torch.device("cuda" if args.cihaz == "cuda" and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4 if cihaz.type == "cpu" else 1)
    paket = V.Paket(args.paket.resolve())
    testler = V.sizinti_testleri(o, paket)
    (cikti / "sizinti.json").write_text(json.dumps(testler, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Sızıntı testleri:", " · ".join(testler), flush=True)

    egitim, dogrulama = paket.cekimler("egitim"), paket.cekimler("dogrulama")
    if args.deneme:
        egitim, dogrulama = egitim[:2], dogrulama[:2]
    tohum, yigin_boyu = ayar["tohum"], ayar["yigin"]
    dog_istek = [(c, V.gizleme_sec(c, 0, tohum + 1), False) for c in dogrulama]
    olcum = sorted(egitim, key=lambda c: random.Random(f"olcum/{tohum}/{c}").random())[:ayar["egitim_olcum"]]
    egt_istek = [(c, V.gizleme_sec(c, 0, tohum + 1), False) for c in olcum]
    veri = V.Asama2Veri(o, paket)

    uzmanlar, kaynak = [], []
    for m, d in enumerate(args.kodlayicilar):
        u, bilgi = uzman_yukle(d if d.suffix == ".pt" else d / "en_iyi.pt", paket)
        if bilgi["uzman"] not in (None, V.SEKANSLAR[m]):
            raise ValueError(f"{d}: {bilgi['uzman']} uzmanı, {V.SEKANSLAR[m]} bekleniyordu.")
        uzmanlar.append(u)
        kaynak.append(bilgi)
    cozucu_model, cozucu_bilgi = uzman_yukle(args.cozucu, paket)
    torch.manual_seed(tohum)
    model = UHibrit(uzmanlar, cozucu_model, ayar["genel"], ayar["capraz"], ayar["capraz_bas"]).to(cihaz)
    model.bellek_tasarrufu = ayar["bellek_tasarrufu"]
    del uzmanlar, cozucu_model
    baslangic_bilgi = None
    if args.baslangic:
        kb = torch.load(args.baslangic, map_location="cpu", weights_only=True)
        if kb["ust"]["paket"] != paket.ozet or kb["ust"]["model"] != "hibrit" or kb["ust"]["ayar"]["genel"] != ayar["genel"]:
            raise ValueError(f"{args.baslangic}: başka paket, hibrit olmayan model ya da farklı genel ayarı.")
        sonuc = model.load_state_dict(kb["model"], strict=False)
        if sonuc.unexpected_keys or any(not k.startswith("capraz.") for k in sonuc.missing_keys):
            raise ValueError(f"Başlangıç ağırlıkları uymuyor: {sonuc}")
        baslangic_bilgi = dict(yol=str(args.baslangic.resolve()), epoch=kb["epoch"])
        print(f"Başlangıç: {args.baslangic} (epoch {kb['epoch']}); yeni katman parametresi: "
              f"{sum(q.numel() for q in model.capraz.parameters()) / 1e6:.2f} M", flush=True)
    kod_param = list(model.kodlayicilar.parameters())
    if model.genel_kod is not None:
        kod_param += list(model.genel_kod.parameters())
    kod_id = {id(q) for q in kod_param}
    diger = [q for q in model.parameters() if id(q) not in kod_id]
    opt = torch.optim.SGD([dict(params=kod_param, carpan=ayar["kod_carpan"]), dict(params=diger, carpan=1.0)],
                          lr=ayar["lr"], momentum=ayar["momentum"], nesterov=True, weight_decay=ayar["wd"])
    olcekleyici = torch.amp.GradScaler(cihaz.type, enabled=cihaz.type == "cuda")
    adim_sayisi = max(1, len(egitim) // yigin_boyu)
    toplam_adim = ayar["epoch"] * adim_sayisi
    ust = dict(model="hibrit", kodlayicilar=kaynak, cozucu=cozucu_bilgi, paket=paket.ozet, egitim=len(egitim),
               deneme=args.deneme, ayar={k: v for k, v in ayar.items() if k not in DURMA_AYARLARI})
    if baslangic_bilgi:
        ust["baslangic"] = baslangic_bilgi
    durum = dict(epoch=0, adim=0, en_iyi=-1.0, en_iyi_epoch=0, tamamlandi=False, gecmis=[])
    son = cikti / "son.pt"
    if son.is_file():
        k = torch.load(son, map_location="cpu", weights_only=True)
        if k["ust"] != ust:
            raise ValueError(f"{son} başka ayarla başlamış:\n  kayıt {k['ust']}\n  şimdi {ust}")
        model.load_state_dict(k["model"])
        opt.load_state_dict(k["opt"])
        olcekleyici.load_state_dict(k["olcekleyici"])
        durum = k["durum"]
        print(f"Sürdürülüyor: {durum['epoch']} epoch + {durum['adim']} adım, en iyi {durum['en_iyi']:.4f} "
              f"(epoch {durum['en_iyi_epoch']})", flush=True)
    else:
        b = olc(model, veri, dog_istek, cihaz, ayar["isci"])
        durum["baslangic_dog"] = b
        print(f"Başlangıç (uzmanların{' + B kodlayıcısının' if ayar['genel'] else ''} ortalaması + B çözücüsü): WT {b[0]:.4f} TC {b[1]:.4f} ET {b[2]:.4f} "
              f"ort {sum(b) / 3:.4f}", flush=True)
    print(f"U-Hibrit: {parametre_sayisi(model) / 1e6:.2f} M parametre, {len(egitim)} eğitim / {len(dogrulama)} "
          f"doğrulama çekimi, epoch başına {adim_sayisi} adım", flush=True)

    def kaydet():
        atomik_kaydet(dict(ust=ust, model=model.state_dict(), opt=opt.state_dict(),
                           olcekleyici=olcekleyici.state_dict(), durum=durum), son)

    signal.signal(signal.SIGTERM, _sinyal)
    signal.signal(signal.SIGINT, _sinyal)
    artirma = V.Artirma()
    alanlar = ["epoch", "kayip", "k_seg", "k_yrd", "k_et", "k_tut", "dog_wt", "dog_tc", "dog_et", "dog_ort",
               "egt_wt", "egt_tc", "egt_et", "egt_ort", "asiri_uyum_farki", "lr_son", "adim_sn", "epoch_dk"]
    while True:
        e = durum["epoch"] + 1
        if durum["epoch"] >= ayar["epoch"] or (
                durum["epoch"] - durum["en_iyi_epoch"] >= ayar["sabir"] and durum["epoch"] >= ayar["en_az_epoch"]):
            durum["tamamlandi"] = True
            kaydet()
            print(f"Eğitim tamam: en iyi doğrulama {durum['en_iyi']:.4f}, epoch {durum['en_iyi_epoch']}", flush=True)
            return 0
        donuk = e <= ayar["isinma"] or ayar["kod_donuk"]
        for q in kod_param:
            q.requires_grad_(not donuk)
        sira = torch.randperm(len(egitim), generator=torch.Generator().manual_seed(tohum * 1000 + e)).tolist()
        secim = [egitim[i] for i in sira][:adim_sayisi * yigin_boyu]
        istekler = [(c, (), False) for c in secim]  # dört sekans okunur; gizleme girişte uygulanır
        bas_adim = durum["adim"]
        model.train()
        t_epoch, t_adim, kayiplar, parcalar = time.time(), [], [], {"seg": [], "yrd": [], "et": [], "tut": []}
        lr = ayar["lr"]
        for yigin in yukleyici(veri, istekler[bas_adim * yigin_boyu:], yigin_boyu, ayar["isci"], cihaz):
            t0 = time.time()
            genel = (e - 1) * adim_sayisi + durum["adim"]
            lr = ayar["lr"] * (1 - genel / toplam_adim) ** 0.9
            for g in opt.param_groups:
                g["lr"] = lr * g["carpan"]
            uretec = torch.Generator().manual_seed(tohum * 10_000_000 + genel)
            x, hedef = V.girdi_kur(yigin, "B", cihaz, artirma, uretec)
            goruntu = x[:, :M]
            a = torch.tensor([[s not in V.gizleme_sec(c, e, tohum) for s in V.SEKANSLAR] for c in yigin["cekim"]],
                             dtype=torch.float32, device=cihaz)
            # Yardımcı: örnek başına açık sekanslardan biri.
            yrd = torch.zeros_like(a)
            for i in range(a.shape[0]):
                aciklar = a[i].nonzero().flatten()
                yrd[i, aciklar[torch.randint(len(aciklar), (1,), generator=uretec)]] = 1
            tutarlilik = ayar["lam_tut"] > 0 and durum["adim"] % ayar["tut_aralik"] == 0 and bool((a < 1).any())
            with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
                acik = [m for m in range(M) if a[:, m].any()]
                ozellik = model.ozellikler(goruntu, acik, [not ayar["kod_donuk"]] * M)
                ciktilar = model.coz(model.birlestir(ozellik, a, model.genel_ozellikler(goruntu, a, not ayar["kod_donuk"])))
                ciktilar_yrd = model.coz(model.birlestir(ozellik, yrd))  # yalnız uzman kolu, B'siz
                if tutarlilik:
                    with torch.no_grad():
                        gizli = [m for m in range(M) if m not in acik]
                        tam = model.ozellikler(goruntu, gizli, [False] * M)
                        tum = [ozellik[m] if ozellik[m] is not None else tam[m] for m in range(M)]
                        tum = [[f.detach() for f in t] for t in tum]
                        birler = torch.ones_like(a)
                        p_tam = torch.sigmoid(model.coz(model.birlestir(
                            tum, birler, model.genel_ozellikler(goruntu, birler, grad=False)))[0].float())
            k_seg = derin_kayip(ciktilar, hedef)
            k_yrd = derin_kayip(ciktilar_yrd, hedef)
            k_et = tversky_et(ciktilar[0], hedef, ayar["tversky_a"], ayar["tversky_b"])
            k_tut = F.binary_cross_entropy_with_logits(ciktilar[0].float(), p_tam) if tutarlilik else torch.zeros((), device=cihaz)
            kayip = k_seg + ayar["lam_yrd"] * k_yrd + ayar["lam_et"] * k_et + ayar["lam_tut"] * k_tut
            if not torch.isfinite(kayip):
                raise FloatingPointError(f"Sonlu olmayan kayıp: epoch {e}, adım {durum['adim']}")
            opt.zero_grad(set_to_none=True)
            olcekleyici.scale(kayip).backward()
            olcekleyici.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], ayar["kirpma"])
            olcekleyici.step(opt)
            olcekleyici.update()
            durum["adim"] += 1
            kayiplar.append(kayip.item())
            for ad, deger in (("seg", k_seg), ("yrd", k_yrd), ("et", k_et)):
                parcalar[ad].append(deger.item())
            if tutarlilik:
                parcalar["tut"].append(k_tut.item())
            t_adim.append(time.time() - t0)
            if durum["adim"] % 25 == 0:
                print(f"{e}. epoch{' (donuk)' if donuk else ''} | {durum['adim']}/{adim_sayisi} | kayıp "
                      f"{sum(kayiplar[-25:]) / len(kayiplar[-25:]):.4f} | lr {lr:.2e} | adım "
                      f"{sum(t_adim[-25:]) / len(t_adim[-25:]):.2f} sn"
                      + (f" | bellek {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if cihaz.type == "cuda" else ""),
                      flush=True)
            if durum["adim"] % ayar["kayit_adim"] == 0 or _dur:
                kaydet()
            if _dur:
                print(f"Durdurma sinyali: {e}. epoch {durum['adim']}. adımda kaydedildi.", flush=True)
                return 0

        dog = olc(model, veri, dog_istek, cihaz, ayar["isci"])
        egt = olc(model, veri, egt_istek, cihaz, ayar["isci"])
        dog_ort, egt_ort = sum(dog) / 3, sum(egt) / 3
        ort = {ad: sum(v) / max(len(v), 1) for ad, v in parcalar.items()}
        satir = dict(epoch=e, kayip=sum(kayiplar) / max(len(kayiplar), 1), k_seg=ort["seg"], k_yrd=ort["yrd"],
                     k_et=ort["et"], k_tut=ort["tut"], dog_wt=dog[0], dog_tc=dog[1], dog_et=dog[2], dog_ort=dog_ort,
                     egt_wt=egt[0], egt_tc=egt[1], egt_et=egt[2], egt_ort=egt_ort, asiri_uyum_farki=egt_ort - dog_ort,
                     lr_son=lr, adim_sn=sum(t_adim) / max(len(t_adim), 1), epoch_dk=(time.time() - t_epoch) / 60)
        durum["gecmis"].append(satir)
        durum["epoch"], durum["adim"] = e, 0
        if dog_ort > durum["en_iyi"]:
            durum["en_iyi"], durum["en_iyi_epoch"] = dog_ort, e
            atomik_kaydet(dict(ust=ust, model=model.state_dict(), epoch=e, dogrulama=dog), cikti / "en_iyi.pt")
        kaydet()
        with (cikti / "epochlar.csv").open("w", newline="", encoding="utf-8") as f:
            yaz = csv.DictWriter(f, alanlar)
            yaz.writeheader()
            yaz.writerows(durum["gecmis"])
        print(f"{e}. epoch | doğrulama WT {dog[0]:.4f} TC {dog[1]:.4f} ET {dog[2]:.4f} ort {dog_ort:.4f} | eğitim ort "
              f"{egt_ort:.4f} (fark {egt_ort - dog_ort:+.4f}) | kayıplar seg {ort['seg']:.3f} yrd {ort['yrd']:.3f} "
              f"et {ort['et']:.3f} tut {ort['tut']:.3f} | {satir['epoch_dk']:.1f} dk"
              + (" | en iyi" if durum["en_iyi_epoch"] == e else ""), flush=True)


if __name__ == "__main__":
    sys.exit(main())
