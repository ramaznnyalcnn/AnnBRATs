# Aşama 2 eğitimi: yerel GPU'da kurulum ve çalıştırma

Bu not, B-mu-sigma modelini kendi bilgisayarında (RTX 4050) eğitecek kişi için. Kaggle kotası harcanmaz ve oturum
süresi sınırı yoktur. Kod ve tohumlar aynı olduğu için sonuç, Kaggle'da koşmuş gibi kullanılabilir.

## 0. Gerekenler

- **İşletim sistemi:** Linux (Ubuntu 24.04 uygun). Windows'ta ancak WSL2 içinde çalışır; kod Linux'a özgü dosya kilidi (`fcntl`) ve
  `fork` kullanıyor.
- **GPU:** NVIDIA sürücüsü kurulu olmalı; `nvidia-smi` çalışmalı.
- **Disk:** En az 30 GB boş yer (indirilen ~11 GB, açılan ~11 GB).
- **Python:** 3.10 ya da üstü.
- **Hesap:** Kaggle hesabı. Üç veri seti bu hesapla paylaşılmış olmalı.
- **Güç ve uyku:** Eğitim saatler sürer. Bilgisayar prize takılı olmalı ve uykuya geçmemeli.

## 1. Python ortamı

Ubuntu 24.04'te önce sanal ortam paketini kurun (sistemde Python 3.12 gelir):

```bash
sudo apt install -y python3-venv
python3 -m venv ~/brats/venv
source ~/brats/venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy nibabel kaggle
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Son satır `True` yazmalı. `False` yazıyorsa PyTorch'un CUDA'lı sürümü kurulmamıştır. Sürücüye uygun komutu
https://pytorch.org adresinden seçip `torch`'u yeniden kurun.

## 2. Kaggle girişi

Bunu kendi hesabınızla, kendiniz yapın:

```bash
kaggle auth login
```

## 3. Verileri indirme (~11 GB)

Kodu iki yerden alabilirsiniz; **yalnız birini** kullanın, ikisi birden `~/brats/girdi` altında olursa koşucu
hangisini bulacağını şaşırır:

- **Kaggle (varsayılan):** aşağıdaki ilk `kaggle` satırı.
- **GitHub:** ilk satır yerine `git clone https://github.com/ramaznnyalcnn/AnnBRATs.git ~/brats/girdi/AnnBRATs`.
  Güncellemeleri `git -C ~/brats/girdi/AnnBRATs pull` ile alırsınız. 5. adımdaki komutta betiğin yolu
  `~/brats/girdi/AnnBRATs/codebase/kaggle_asama2.py` olur.

```bash
mkdir -p ~/brats/girdi && cd ~/brats/girdi
kaggle datasets download -d ramaznnyalcnn/brats-asama2-kod -p kod --unzip
kaggle datasets download -d ramaznnyalcnn/brats-asama1-onbellek -p onbellek --unzip
kaggle datasets download -d ramaznnyalcnn/brats-asama2-paket -p paket --unzip
```

Paket tek bir dosya olarak gelir: `paket/asama2-paket.paket` (~7,2 GB). Elle açmayın; eğitim betiği ilk
çalıştırmada kendisi açar.

`403 Forbidden` hatası alırsanız veri seti sizinle henüz paylaşılmamıştır.

## 4. GPU ölçümü (~1 dakika)

```bash
cd ~/brats/girdi/kod && python gpu_olcumu.py
```

Çıktıda `yığın 2:` satırı bir bellek ve bir adım süresi göstermeli. Bu satırda `BELLEK YETMEDİ` yazıyorsa eğitimi
başlatmayın, çıktının tamamını gönderin.

## 5. Eğitimi başlatma

```bash
cd ~/brats
ASAMA2_GIRDI=~/brats/girdi ASAMA2_CALISMA=~/brats/calisma ASAMA2_GOREV=gorev-yerel.json \
  systemd-inhibit --what=sleep:idle --why="Aşama 2 eğitimi" python ~/brats/girdi/kod/kaggle_asama2.py
```

`systemd-inhibit` çalıştığı sürece bilgisayarın uykuya geçmesini engeller. Kapak kapatılınca uyumaması için
ayrıca Ayarlar → Güç bölümünde kapak davranışını değiştirin ya da kapağı açık bırakın.

- İlk çalıştırmada veri önbelleği `~/brats/calisma/veri` altına açılır. Bu birkaç dakika sürer.
- Önce sızıntı testleri çalışır, sonra eğitim başlar. İlerleme şu dosyaya yazılır:
  `~/brats/calisma/B-mu-sigma.out`. İzlemek için başka bir terminalde:
  `tail -f ~/brats/calisma/B-mu-sigma.out`
- **Durdurma:** Ctrl-C. Eğitim o adımda kaydedip çıkar.
- **Sürdürme:** Aynı komutu yeniden çalıştırın. Kaldığı yerden devam eder; önbelleği yeniden açmaz.
- **Bitiş:** Eğitim en fazla 80 epoch sürer. Doğrulama 10 epoch boyunca iyileşmezse daha erken durur.

## 6. Pilot kontrolü: 15. epoch'tan sonra

Şu dosyayı gönderin:

```
~/brats/calisma/codebase/sonuclar/asama2/B-mu-sigma/epochlar.csv
```

Eğitimi durdurmayın; dosyaya bakılırken eğitim devam edebilir. Sonuca göre ya devam edilir ya da tek bir ayar
değiştirilip eğitim yeniden başlatılır.

## 7. Eğitim bitince

`~/brats/calisma/codebase/sonuclar/asama2/B-mu-sigma/` klasörünün tamamını gönderin. Klasör yaklaşık 150 MB'tır ve
içinde `en_iyi.pt`, `son.pt`, `epochlar.csv`, `sizinti.json` bulunur.

Gönderme yollarından biri, bu klasörü kendi hesabınızda özel bir Kaggle veri seti olarak yüklemek:

```bash
cd ~/brats/calisma/codebase/sonuclar/asama2/B-mu-sigma
kaggle datasets init -p .   # oluşan dataset-metadata.json'da title ve id'yi "brats-asama2-b-mu-sigma" yapın
kaggle datasets create -p .
```

Ardından veri setinin sayfasında *Settings → Sharing* bölümüne girip `ramaznnyalcnn` kullanıcısını ekleyin.
