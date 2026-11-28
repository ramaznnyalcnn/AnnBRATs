"""Aşama 3: tek sekans uzmanı. Elde yalnız bir sekans (ör. T1 = t1n) varken segmentasyon için ayrı eğitilen U-Net.

Aşama 2 dosyaları değişmez; veri, model ve kayıp oradan alınır. Girdi B ile aynı 8 kanaldır (açık sekansın görüntüsü,
diğer üçü 0; erişim maskesi yalnız açık sekansta 1). Böylece B'nin ağırlıklarından başlanabilir ve uzman, değerlendirmede
bir "B" modeli gibi yüklenir.

Alt komutlar:
  egit  --acik t1n --paket P --cikti D [--baslangic B/en_iyi.pt] [--yari A|B] [--ayar JSON] [--deneme]
        Eğitim, doğrulama ve eğitim ölçümü hep aynı görünümde: yalnız --acik açık.
        --yari: eğitimi Aşama 1'in hasta yarısıyla sınırlar (çapraz katlama). A = F-A'nın gördüğü çekimler
        (manifestte kaynak F-B), B = F-B'nin gördükleri. Çapraz katlamalı modeller --baslangic ile B'den
        başlatılamaz: B bütün eğitim çekimlerini gördü, katman dışı tahminler iyimser olur.
  olc   --acik t1n --paket P --modeller D1 D2 ... --cikti C [--tta 8]
        Doğrulamada yalnız --acik açıkken her modelin çekim başına Dice'ı (TTA, 0,5 eşiği, iç içe bölgeler);
        ilk model taban kabul edilir, diğerleri ona karşı hasta düzeyinde eşleştirilmiş önyüklemeyle kıyaslanır.

Ortam: ASAMA1_ONBELLEK, ASAMA1_KAYNAK, ASAMA1_SOGUMA (Aşama 2 eğitimindeki gibi).
"""
import argparse
import csv
import json
import random
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

import asama2_veri as V
from asama2_egitim import atomik_kaydet, olc, yukleyici
from asama2_model import UNet3B, derin_kayip, parametre_sayisi
from asama2_paket import asama1_ortami

AYAR = dict(taban=24, seviye=5, artik=False, yigin=2, epoch=30, sabir=10, en_az_epoch=5, lr=2e-3, momentum=0.99,
            wd=3e-5, kirpma=12.0, tohum=42, isci=3, egitim_olcum=64, kayit_adim=100)
DURMA_AYARLARI = {"sabir", "en_az_epoch", "isci", "kayit_adim"}
KARISIM_W = (0.25, 0.5, 0.75)
YARI_KAYNAK = {"A": "F-B", "B": "F-A"}  # yarı → manifestteki kaynağı (onu görmemiş Aşama 1 modeli)

_dur = False


def _sinyal(*_):
    global _dur
    _dur = True


def gizli_kume(acik):
    if acik not in V.SEKANSLAR:
        raise ValueError(f"Bilinmeyen sekans: {acik}")
    return tuple(s for s in V.SEKANSLAR if s != acik)


def yari_cekimleri(paket, egitim, yari, hasta):
    kaynak = YARI_KAYNAK[yari]
    secilen = [c for c in egitim if paket.manifest["cekimler"][c]["kaynak"] == [kaynak]]
    diger = set(egitim) - set(secilen)
    if {hasta[c] for c in secilen} & {hasta[c] for c in diger}:
        raise ValueError("Yarılar hasta paylaşıyor.")
    return secilen


def egit(args):
    deneme = dict(taban=4, epoch=2, en_az_epoch=0, yigin=1, isci=0, egitim_olcum=1, kayit_adim=1) if args.deneme else {}
    ayar = {**AYAR, **deneme, **json.loads(args.ayar)}
    if set(ayar) - set(AYAR):
        raise ValueError(f"Bilinmeyen ayar: {set(ayar) - set(AYAR)}")
    if args.yari and args.baslangic:
        raise ValueError("Çapraz katlamalı model (--yari) B'nin ağırlıklarından başlatılamaz (sızıntı).")
    gizli = gizli_kume(args.acik)
    cikti = args.cikti.resolve()
    cikti.mkdir(parents=True, exist_ok=True)
    o = asama1_ortami(cikti / "asama1-ortami", args.cihaz, korumali=False)
    cihaz = torch.device("cuda" if args.cihaz == "cuda" and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2 if cihaz.type == "cpu" else 1)
    paket = V.Paket(args.paket.resolve())
    testler = V.sizinti_testleri(o, paket)
    (cikti / "sizinti.json").write_text(json.dumps(testler, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Sızıntı testleri:", " · ".join(testler), flush=True)

    egitim, dogrulama = paket.cekimler("egitim"), paket.cekimler("dogrulama")
    if args.yari:
        egitim = yari_cekimleri(paket, egitim, args.yari, o["hasta"])
    if args.deneme:
        egitim, dogrulama = egitim[:2], dogrulama[:2]
    tohum, yigin_boyu = ayar["tohum"], ayar["yigin"]
    dog_istek = [(c, gizli, False) for c in dogrulama]
    olcum = sorted(egitim, key=lambda c: random.Random(f"olcum/{tohum}/{c}").random())[:ayar["egitim_olcum"]]
    egt_istek = [(c, gizli, False) for c in olcum]
    veri = V.Asama2Veri(o, paket)

    torch.manual_seed(tohum)
    model = UNet3B(V.KANAL["B"], ayar["taban"], ayar["seviye"], artik=ayar["artik"]).to(cihaz)
    baslangic = None
    if args.baslangic:
        k = torch.load(args.baslangic, map_location="cpu", weights_only=True)
        if k["ust"]["paket"] != paket.ozet or k["ust"]["model"] != "B":
            raise ValueError("Başlangıç ağırlığı başka paketten ya da B dışı bir modelden.")
        model.load_state_dict(k["model"])
        baslangic = dict(yol=str(Path(args.baslangic).resolve()), epoch=k["epoch"])
    opt = torch.optim.SGD(model.parameters(), lr=ayar["lr"], momentum=ayar["momentum"], nesterov=True,
                          weight_decay=ayar["wd"])
    olcekleyici = torch.amp.GradScaler(cihaz.type, enabled=cihaz.type == "cuda")
    adim_sayisi = max(1, len(egitim) // yigin_boyu)
    toplam_adim = ayar["epoch"] * adim_sayisi
    ust = dict(model="B", uzman=args.acik, yari=args.yari, baslangic=baslangic, paket=paket.ozet, egitim=len(egitim),
               deneme=args.deneme, ayar={k: v for k, v in ayar.items() if k not in DURMA_AYARLARI})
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
    elif baslangic:
        # Başlangıç noktasının bu görünümdeki skoru: uzmanın geçmesi gereken çizgi.
        b = olc(model, veri, dog_istek, "B", cihaz, ayar["isci"])
        durum["baslangic_dog"] = b
        print(f"Başlangıç (epoch {baslangic['epoch']}) yalnız {args.acik}: WT {b[0]:.4f} TC {b[1]:.4f} ET {b[2]:.4f} "
              f"ort {sum(b) / 3:.4f}", flush=True)
    print(f"Uzman {args.acik}{' yarı ' + args.yari if args.yari else ''}: {parametre_sayisi(model) / 1e6:.2f} M parametre, "
          f"{len(egitim)} eğitim / {len(dogrulama)} doğrulama çekimi, epoch başına {adim_sayisi} adım", flush=True)

    def kaydet():
        atomik_kaydet(dict(ust=ust, model=model.state_dict(), opt=opt.state_dict(),
                           olcekleyici=olcekleyici.state_dict(), durum=durum), son)

    signal.signal(signal.SIGTERM, _sinyal)
    signal.signal(signal.SIGINT, _sinyal)
    artirma = V.Artirma()
    alanlar = ["epoch", "kayip", "dog_wt", "dog_tc", "dog_et", "dog_ort", "egt_wt", "egt_tc", "egt_et", "egt_ort",
               "asiri_uyum_farki", "lr_son", "adim_sn", "epoch_dk"]
    while True:
        e = durum["epoch"] + 1
        if durum["epoch"] >= ayar["epoch"] or (
                durum["epoch"] - durum["en_iyi_epoch"] >= ayar["sabir"] and durum["epoch"] >= ayar["en_az_epoch"]):
            durum["tamamlandi"] = True
            kaydet()
            print(f"Eğitim tamam: en iyi doğrulama {durum['en_iyi']:.4f}, epoch {durum['en_iyi_epoch']}", flush=True)
            return 0
        sira = torch.randperm(len(egitim), generator=torch.Generator().manual_seed(tohum * 1000 + e)).tolist()
        istekler = [(egitim[i], gizli, False) for i in sira][:adim_sayisi * yigin_boyu]
        bas_adim = durum["adim"]
        model.train()
        t_epoch, t_adim, kayiplar = time.time(), [], []
        lr = ayar["lr"]
        for yigin in yukleyici(veri, istekler[bas_adim * yigin_boyu:], yigin_boyu, ayar["isci"], cihaz):
            t0 = time.time()
            genel = (e - 1) * adim_sayisi + durum["adim"]
            lr = ayar["lr"] * (1 - genel / toplam_adim) ** 0.9
            for g in opt.param_groups:
                g["lr"] = lr
            uretec = torch.Generator().manual_seed(tohum * 10_000_000 + genel)
            x, hedef = V.girdi_kur(yigin, "B", cihaz, artirma, uretec)
            with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
                ciktilar = model(x)
            kayip = derin_kayip(ciktilar, hedef)
            if not torch.isfinite(kayip):
                raise FloatingPointError(f"Sonlu olmayan kayıp: epoch {e}, adım {durum['adim']}")
            opt.zero_grad(set_to_none=True)
            olcekleyici.scale(kayip).backward()
            olcekleyici.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), ayar["kirpma"])
            olcekleyici.step(opt)
            olcekleyici.update()
            durum["adim"] += 1
            kayiplar.append(kayip.item())
            t_adim.append(time.time() - t0)
            if durum["adim"] % 25 == 0:
                print(f"{e}. epoch | {durum['adim']}/{adim_sayisi} | kayıp {sum(kayiplar[-25:]) / len(kayiplar[-25:]):.4f}"
                      f" | lr {lr:.2e} | adım {sum(t_adim[-25:]) / len(t_adim[-25:]):.2f} sn", flush=True)
            if durum["adim"] % ayar["kayit_adim"] == 0 or _dur:
                kaydet()
            if _dur:
                print(f"Durdurma sinyali: {e}. epoch {durum['adim']}. adımda kaydedildi.", flush=True)
                return 0

        dog = olc(model, veri, dog_istek, "B", cihaz, ayar["isci"])
        egt = olc(model, veri, egt_istek, "B", cihaz, ayar["isci"])
        dog_ort, egt_ort = sum(dog) / 3, sum(egt) / 3
        satir = dict(epoch=e, kayip=sum(kayiplar) / max(len(kayiplar), 1), dog_wt=dog[0], dog_tc=dog[1], dog_et=dog[2],
                     dog_ort=dog_ort, egt_wt=egt[0], egt_tc=egt[1], egt_et=egt[2], egt_ort=egt_ort,
                     asiri_uyum_farki=egt_ort - dog_ort, lr_son=lr,
                     adim_sn=sum(t_adim) / max(len(t_adim), 1), epoch_dk=(time.time() - t_epoch) / 60)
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
              f"{egt_ort:.4f} (fark {egt_ort - dog_ort:+.4f}) | {satir['epoch_dk']:.1f} dk"
              + (" | en iyi" if durum["en_iyi_epoch"] == e else ""), flush=True)


@torch.no_grad()
def olc_komutu(args):
    gizli = gizli_kume(args.acik)
    cikti = args.cikti.resolve()
    cikti.mkdir(parents=True, exist_ok=True)
    o = asama1_ortami(cikti / "asama1-ortami", args.cihaz, korumali=False)
    cihaz = torch.device("cuda" if args.cihaz == "cuda" and torch.cuda.is_available() else "cpu")
    paket = V.Paket(args.paket.resolve())
    dogrulama = paket.cekimler("dogrulama")[: 2 if args.deneme else None]
    modeller = {}
    for d in args.modeller:
        k = torch.load(Path(d) / "en_iyi.pt", map_location="cpu", weights_only=True)
        if k["ust"]["paket"] != paket.ozet or k["ust"]["model"] != "B":
            raise ValueError(f"{d}: başka paket ya da B dışı model.")
        a = k["ust"]["ayar"]
        m = UNet3B(V.KANAL["B"], a["taban"], a["seviye"], artik=a["artik"])
        m.load_state_dict(k["model"])
        modeller[f"{Path(d).name}@e{k['epoch']}"] = m.to(cihaz).eval()
    print("Modeller:", ", ".join(modeller), flush=True)
    satirlar = []
    veri = V.Asama2Veri(o, paket)
    adlar = list(modeller)
    for n, yigin in enumerate(yukleyici(veri, [(c, gizli, False) for c in dogrulama], 1, 0, cihaz), 1):
        c = yigin["cekim"][0]
        x, hedef = V.girdi_kur(yigin, "B", cihaz)
        gercek = hedef > 0.5
        olasilik = {}
        for ad, m in modeller.items():
            olasilik[ad] = V.tta_tahmin(m, x, args.tta)
            d = V.dice_skoru(V.ayrik(olasilik[ad]), gercek)[0].tolist()
            satirlar.append(dict(model=ad, cekim=c, hasta=o["hasta"][c], wt=d[0], tc=d[1], et=d[2], ort=sum(d) / 3))
        # Karışım (ilk iki model): p = (1 − w)·p_ilk + w·p_ikinci; w doğrulamada seçilir, iyimserdir.
        if args.karisim and len(adlar) >= 2:
            for w in KARISIM_W:
                p = (1 - w) * olasilik[adlar[0]] + w * olasilik[adlar[1]]
                d = V.dice_skoru(V.ayrik(p), gercek)[0].tolist()
                satirlar.append(dict(model=f"karisim_w{w}", cekim=c, hasta=o["hasta"][c], wt=d[0], tc=d[1], et=d[2],
                                     ort=sum(d) / 3))
        if n % 25 == 0:
            print(f"{n}/{len(dogrulama)} çekim", flush=True)
    with (cikti / f"olcum-{args.acik}.csv").open("w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, list(satirlar[0]))
        yaz.writeheader()
        yaz.writerows(satirlar)
    # Hasta düzeyi: önce hasta içinde ortalama, sonra hastalar üzerinden.
    hasta = defaultdict(lambda: defaultdict(list))
    for s in satirlar:
        hasta[s["model"]][s["hasta"]].append(s)
    adlar = list(dict.fromkeys(s["model"] for s in satirlar))
    kisiler = sorted(hasta[adlar[0]])

    def hd(ad, k):
        return torch.tensor([sum(s[k] for s in hasta[ad][h]) / len(hasta[ad][h]) for h in kisiler])

    ozet = {}
    for ad in adlar:
        ozet[ad] = {k: hd(ad, k).mean().item() for k in ("wt", "tc", "et", "ort")}
        print(f"{ad:40s} yalnız {args.acik}: " + " ".join(f"{k.upper()} {v:.4f}" for k, v in ozet[ad].items()))
    g = torch.Generator().manual_seed(0)
    for ad in adlar[1:]:
        for k in ("wt", "tc", "et", "ort"):
            fark = hd(ad, k) - hd(adlar[0], k)
            ornek = torch.randint(len(fark), (10_000, len(fark)), generator=g)
            ort = fark[ornek].mean(1)
            alt, ust = torch.quantile(ort, torch.tensor([0.025, 0.975])).tolist()
            p = min(1.0, 2 * min((ort <= 0).float().mean().item(), (ort >= 0).float().mean().item()))
            ozet[ad][f"fark_{k}"] = dict(fark=fark.mean().item(), ga=[alt, ust], p=p)
            print(f"  {ad} − {adlar[0]} {k}: {fark.mean().item():+.4f} [{alt:+.4f}, {ust:+.4f}] p={p:.4f} (n={len(fark)})")
    (cikti / f"ozet-{args.acik}.json").write_text(json.dumps(ozet, indent=1), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("komut", choices=("egit", "olc"))
    p.add_argument("--acik", default="t1n", choices=V.SEKANSLAR)
    p.add_argument("--paket", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--baslangic", type=Path)
    p.add_argument("--yari", choices=("A", "B"))
    p.add_argument("--ayar", default="{}")
    p.add_argument("--modeller", nargs="+", default=[])
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--karisim", action="store_true", help="olc: ilk iki modelin ağırlıklı ortalamasını da ölç")
    p.add_argument("--cihaz", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deneme", action="store_true")
    args = p.parse_args()
    return egit(args) if args.komut == "egit" else olc_komutu(args)


if __name__ == "__main__":
    sys.exit(main())
