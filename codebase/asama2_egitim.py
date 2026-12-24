"""Aşama 2 eğitimi: tek bir U-Net (B, B-mu ya da B-mu-sigma).

Üç model aynı ayarla, aynı tohumla ve aynı gizleme sırasıyla eğitilir; yalnız giriş kanalları farklıdır.
Eğitim tarifi nnU-Net'ten, arama yapılmadan sabittir (bkz. docs/asama2-plani.md).

  python asama2_egitim.py --model B-mu --paket sonuclar/asama2-paket --cikti sonuclar/asama2/B-mu

Çıktı klasörü: son.pt (her `kayit_adim` adımda ve epoch sonunda; SIGTERM'de hemen), en_iyi.pt (doğrulamada en iyi
epoch), epochlar.csv, sizinti.json. Aynı klasörle yeniden çalıştırılırsa kaldığı adımdan sürer; ayarlar eğitimi
değiştirecek biçimde farklıysa durur. sabir, en_az_epoch, isci ve kayit_adim yalnız durma ve hız ayarıdır, sürdürmede
değiştirilebilir.
"""
import argparse
import csv
import json
import random
import signal
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import asama2_veri as V
from asama2_model import UNet3B, derin_kayip, parametre_sayisi
from asama2_paket import asama1_ortami

KOD = Path(__file__).resolve().parent
AYAR = dict(taban=24, seviye=5, artik=False, yigin=2, epoch=80, sabir=10, en_az_epoch=20, lr=1e-2, momentum=0.99,
            wd=3e-5, kirpma=12.0, tohum=42, isci=3, egitim_olcum=64, kayit_adim=100, kaynak_dogrulama="ortalama")
DURMA_AYARLARI = {"sabir", "en_az_epoch", "isci", "kayit_adim"}

_dur = False


def _sinyal(*_):
    global _dur
    _dur = True


def yukleyici(veri, istekler, yigin, isci, cihaz):
    return DataLoader(veri, batch_size=yigin, sampler=istekler, num_workers=isci, pin_memory=cihaz.type == "cuda",
                      drop_last=False, persistent_workers=False, prefetch_factor=2 if isci else None,
                      multiprocessing_context=V.ISCI_BAGLAMI if isci else None)


@torch.no_grad()
def olc(model, veri, istekler, model_turu, cihaz, isci):
    """Sabit görünümlerde WT/TC/ET Dice ortalaması (0,5 eşiği, TTA ve son işlem yok)."""
    model.eval()
    skorlar = []
    for yigin in yukleyici(veri, istekler, 1, isci, cihaz):
        x, hedef = V.girdi_kur(yigin, model_turu, cihaz)
        with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
            logit = model(x)
        skorlar.append(V.dice_skoru(V.ayrik(torch.sigmoid(logit.float())), hedef > 0.5).cpu())
    return torch.cat(skorlar).mean(0).tolist()


def atomik_kaydet(veri, yol):
    gecici = yol.with_suffix(".tmp")
    torch.save(veri, gecici)
    gecici.replace(yol)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(V.KANAL), required=True)
    p.add_argument("--paket", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--ayar", default="{}", help='AYAR üzerine JSON, ör. \'{"epoch": 60}\'')
    p.add_argument("--cihaz", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deneme", action="store_true", help="Duman sınaması: küçük ağ, 1 epoch, bölüm başına 2 çekim")
    args = p.parse_args()
    deneme = dict(taban=4, epoch=2, en_az_epoch=0, yigin=1, isci=0, egitim_olcum=1, kayit_adim=1) if args.deneme else {}
    ayar = {**AYAR, **deneme, **json.loads(args.ayar)}  # elle verilen ayar en son
    if set(ayar) - set(AYAR):
        raise ValueError(f"Bilinmeyen ayar: {set(ayar) - set(AYAR)}")
    paket_dizini, cikti = args.paket.resolve(), args.cikti.resolve()
    cikti.mkdir(parents=True, exist_ok=True)

    o = asama1_ortami(cikti / "asama1-ortami", args.cihaz, korumali=False)
    cihaz = torch.device("cuda" if args.cihaz == "cuda" and torch.cuda.is_available() else "cpu")
    if args.cihaz == "cuda" and cihaz.type != "cuda":
        raise RuntimeError("CUDA yok; CPU için --cihaz cpu verin.")
    torch.set_num_threads(2 if cihaz.type == "cpu" else 1)
    paket = V.Paket(paket_dizini)
    testler = V.sizinti_testleri(o, paket)
    (cikti / "sizinti.json").write_text(json.dumps(testler, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Sızıntı testleri:", " · ".join(testler), flush=True)

    egitim, dogrulama = paket.cekimler("egitim"), paket.cekimler("dogrulama")
    if args.deneme:
        egitim, dogrulama = egitim[:2], dogrulama[:2]
    tohum, yigin_boyu = ayar["tohum"], ayar["yigin"]
    # Sabit görünümler: doğrulamada her çekime bir gizleme (aynı dağılımdan), eğitim ölçümünde sabit 64 çekim.
    dog_istek = [(c, V.gizleme_sec(c, 0, tohum + 1), False) for c in dogrulama]
    olcum_cekimleri = sorted(egitim, key=lambda c: random.Random(f"olcum/{tohum}/{c}").random())[:ayar["egitim_olcum"]]
    egt_istek = [(c, V.gizleme_sec(c, 0, tohum + 1), False) for c in olcum_cekimleri]
    veri = V.Asama2Veri(o, paket)
    dog_veri = V.Asama2Veri(o, paket, kaynak=ayar["kaynak_dogrulama"])

    torch.manual_seed(tohum)
    model = UNet3B(V.KANAL[args.model], ayar["taban"], ayar["seviye"], artik=ayar["artik"]).to(cihaz)
    opt = torch.optim.SGD(model.parameters(), lr=ayar["lr"], momentum=ayar["momentum"], nesterov=True,
                          weight_decay=ayar["wd"])
    olcekleyici = torch.amp.GradScaler(cihaz.type, enabled=cihaz.type == "cuda")
    adim_sayisi = max(1, len(egitim) // yigin_boyu)
    toplam_adim = ayar["epoch"] * adim_sayisi
    ust = dict(model=args.model, paket=paket.ozet, egitim=len(egitim), deneme=args.deneme,
               ayar={k: v for k, v in ayar.items() if k not in DURMA_AYARLARI})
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
        print(f"Sürdürülüyor: {durum['epoch']} epoch + {durum['adim']} adım tamam, en iyi {durum['en_iyi']:.4f} "
              f"(epoch {durum['en_iyi_epoch']})", flush=True)
    print(f"{args.model}: {V.KANAL[args.model]} kanal, {parametre_sayisi(model) / 1e6:.2f} M parametre, "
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
        istekler = [(egitim[i], V.gizleme_sec(egitim[i], e, tohum), V.mu_birakilsin_mi(egitim[i], e, tohum))
                    for i in sira][:adim_sayisi * yigin_boyu]
        bas_adim = durum["adim"]
        model.train()
        t_epoch, t_adim, kayiplar = time.time(), [], []  # sürdürülen epoch'ta yalnız bu oturumun adımları
        lr = ayar["lr"] * (1 - ((e - 1) * adim_sayisi + bas_adim) / toplam_adim) ** 0.9
        for yigin in yukleyici(veri, istekler[bas_adim * yigin_boyu:], yigin_boyu, ayar["isci"], cihaz):
            t0 = time.time()
            genel = (e - 1) * adim_sayisi + durum["adim"]
            lr = ayar["lr"] * (1 - genel / toplam_adim) ** 0.9
            for g in opt.param_groups:
                g["lr"] = lr
            # Artırmanın rastgeleliği de (tohum, genel adım) ile belirlenir; sürdürülen koşu aynı yolu izler.
            uretec = torch.Generator().manual_seed(tohum * 10_000_000 + genel)
            x, hedef = V.girdi_kur(yigin, args.model, cihaz, artirma, uretec)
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

        dog = olc(model, dog_veri, dog_istek, args.model, cihaz, ayar["isci"])
        egt = olc(model, veri, egt_istek, args.model, cihaz, ayar["isci"])
        dog_ort, egt_ort = sum(dog) / 3, sum(egt) / 3
        satir = dict(epoch=e, kayip=sum(kayiplar) / max(len(kayiplar), 1), dog_wt=dog[0], dog_tc=dog[1], dog_et=dog[2],
                     dog_ort=dog_ort, egt_wt=egt[0], egt_tc=egt[1], egt_et=egt[2], egt_ort=egt_ort,
                     asiri_uyum_farki=egt_ort - dog_ort, lr_son=lr,
                     adim_sn=sum(t_adim) / max(len(t_adim), 1), epoch_dk=(time.time() - t_epoch) / 60)
        durum["gecmis"].append({k: v for k, v in satir.items() if k in alanlar})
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


if __name__ == "__main__":
    sys.exit(main())
