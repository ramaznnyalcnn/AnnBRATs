"""Aşama 2 U-Net'inin bu GPU'da sığıp sığmadığını ve adım süresini ölçer (veri gerekmez, ~1 dakika).

Gerçek ayarlar: 20 giriş kanalı (B-mu-sigma), taban 24, 128³, AMP, SGD. Yığın 1 ve 2 denenir; eğitim yığın 2 ister.
"""
import time

import torch

from asama2_model import UNet3B, derin_kayip


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA yok: PyTorch'un CUDA'lı sürümü kurulu değil ya da sürücü eksik.")
    cihaz = torch.device("cuda")
    ozellik = torch.cuda.get_device_properties(0)
    print(f"{ozellik.name} · {ozellik.total_memory / 2**30:.2f} GiB · torch {torch.__version__}")
    for yigin in (1, 2):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = UNet3B(20, 24).to(cihaz).train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99, nesterov=True)
        olcekleyici = torch.amp.GradScaler()
        x = torch.randn(yigin, 20, 128, 128, 128, device=cihaz)
        hedef = (torch.rand(yigin, 3, 128, 128, 128, device=cihaz) > 0.9).float()
        try:
            sureler = []
            for _ in range(8):
                torch.cuda.synchronize()
                t = time.time()
                with torch.autocast("cuda", dtype=torch.float16):
                    kayip = derin_kayip(model(x), hedef)
                opt.zero_grad(set_to_none=True)
                olcekleyici.scale(kayip).backward()
                olcekleyici.step(opt)
                olcekleyici.update()
                torch.cuda.synchronize()
                sureler.append(time.time() - t)
            print(f"yığın {yigin}: tepe {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
                  f"adım {sum(sureler[3:]) / len(sureler[3:]):.2f} sn")
        except torch.OutOfMemoryError:
            print(f"yığın {yigin}: BELLEK YETMEDİ")
        del model, opt, x, hedef


if __name__ == "__main__":
    main()
