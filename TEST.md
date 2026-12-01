# Kilitli test: nasıl çalıştırılır?

> **Durum: yapıldı.** Kilitli test 1 Aralık 2026'da Kaggle'da (tek T4, ~3 saat) bir kez çalıştırıldı. Çıktılar
> `codebase/sonuclar/asama3/test15/` altında, özet `asama3-plani.md` §5'te ve final raporunun §5.6'sında.
> **Tekrar çalıştırma.**

Test bölmesi (170 hasta, 188 çekim) proje boyunca hiç açılmadı. Bu belge, modelleri test setinde **bir kez**
ölçmek içindir. Komut, çıktı klasöründe `olcum15.csv` varsa testi ikinci kez çalıştırmayı reddeder.

## Gerekenler

| Ne | Nereden | Nereye |
|---|---|---|
| Kod | bu depo, `asama3` dalı | — |
| Ağırlıklar (7 dosya, ~580 MB) | GitHub Releases: `agirliklar-v1` | `codebase/sonuclar/...` (aşağıdaki tablo) |
| Aşama 2 paketi (6,8 GB) | Kaggle veri seti `brats-asama2-paket` (test çekimlerini de içerir) | `codebase/veri/asama2-paket/` |
| BraTS 2023 GLI zip'i | elindeki özgün dosya | `codebase/veri/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip` |

Ağırlıklar ve yerleri:

| Release dosyası | Kopyalanacağı yer |
|---|---|
| `B-devam.pt` | `codebase/sonuclar/asama2/B-devam/en_iyi.pt` |
| `U1-tam.pt` (T1 uzmanı) | `codebase/sonuclar/asama3/U1-tam/en_iyi.pt` |
| `U2-tam.pt` (T2) | `codebase/sonuclar/asama3/U2-tam/en_iyi.pt` |
| `U3-tam.pt` (FLAIR) | `codebase/sonuclar/asama3/U3-tam/en_iyi.pt` |
| `U4-tam.pt` (T1c) | `codebase/sonuclar/asama3/U4-tam/en_iyi.pt` |
| `U-Hibrit.pt` | `codebase/sonuclar/asama3/U-Hibrit/en_iyi.pt` |
| `U-Hibrit-B.pt` (ana model, e70) | `codebase/sonuclar/asama3/U-Hibrit-B/en_iyi.pt` |

`SHA256SUMS` ile dosyaları doğrula: `sha256sum -c SHA256SUMS`.

Kurulum için `codebase/KURULUM.md` dosyasına bak (Python, PyTorch, nibabel). İlk çalıştırmada test hacimleri
zip'ten okunup önbelleğe yazılır (`codebase/veri/onbellek/`); bu birkaç dakika sürer.

## 1. Deneme (test kilidini açmaz)

İki doğrulama çekimiyle bütün kod yolunu, özgün ızgarada Dice dahil, sınar:

```bash
cd codebase
python asama3_olc15.py --bolum test --deneme --paket veri/asama2-paket --cikti sonuclar/asama3/test15-deneme \
  --b sonuclar/asama2/B-devam --hibrit sonuclar/asama3/U-Hibrit-B sonuclar/asama3/U-Hibrit \
  --uzmanlar sonuclar/asama3/U1-tam sonuclar/asama3/U4-tam sonuclar/asama3/U2-tam sonuclar/asama3/U3-tam
```

Hata vermeden "Hasta düzeyi ortalama" tablosunu basmalı. Sorun çıkarsa testi çalıştırmadan önce haber ver.

## 2. Kilitli test (bir kez)

```bash
python asama3_olc15.py --bolum test --paket veri/asama2-paket --cikti sonuclar/asama3/test15 \
  --b sonuclar/asama2/B-devam --hibrit sonuclar/asama3/U-Hibrit-B sonuclar/asama3/U-Hibrit \
  --uzmanlar sonuclar/asama3/U1-tam sonuclar/asama3/U4-tam sonuclar/asama3/U2-tam sonuclar/asama3/U3-tam \
  2>&1 | tee sonuclar/asama3/test15.log
```

- Süre: 188 çekim × 15 kombinasyon × TTA-8. RTX 4050'de çekim başına ~35 sn, toplam ~2 saat.
- Ara sonuçlar her 10 çekimde `olcum15.csv`'ye yazılır. Kesilirse klasörü silmeden önce haber ver.
- Çıktılar: `sonuclar/asama3/test15/olcum15.csv` ve `ozet15.json`. `y_` ile başlayan sütunlar özgün
  240×240×155 ızgaradaki Dice'tır.

Bu iki dosyayı ve `test15.log`'u geri gönder.

## Neler ölçülüyor?

- **B-devam** (taban), **U-Hibrit-B** (ana model), **U-Hibrit**, **uzman** (yalnız tek sekans görünümlerinde) ve
  **yönlendirme** (tek sekansta uzman, diğer durumlarda hibrit).
- 15 açık sekans kombinasyonunun her birinde WT / TC / ET Dice'ı.
- Hasta düzeyinde ortalama ve tabana karşı eşleştirilmiş önyükleme (%95 GA).
- Eşik 0,5'tir, son işlem yoktur. Doğrulamadaki sayılarla birebir aynı protokoldür.

## Kaggle yolu (kullanılan)

13 GB'lık BraTS zip'ini yüklememek için `codebase/kaggle-test/kaggle_test.py` şunları kullanır:

- `brats-asama1-onbellek` ve `brats-asama2-paket` veri setleri (eğitimde kullanılanlarla aynı).
- `brats-asama3-test-girdi` veri seti:
  - 7 ağırlık ve `SHA256SUMS`;
  - `test-onbellek.paket`: 188 test çekiminin önbelleğe alınmış 4 sekansı;
  - `test-seg.paket`: özgün zip'ten yalnız gereken seg üyeleri (aynı ad ve CRC, ~10 MB).

`asama3_olc15.py --seg-zip` bu küçük zip'teki her üyeyi özgün arşivin manifestiyle (ad + CRC) denetler. Okuma yolu
değişmez; envanter ve önbellek adları yine özgün arşivin manifestinden gelir.

Kaggle her `.zip` ve `.tar` dosyasını açtığı (ve `.nii.gz`'leri çözdüğü) için arşivler `.paket` uzantısıyla
yüklenir. Önce `KIP = "deneme"` ile 2 doğrulama çekiminde sına, sonra `KIP = "test"` ile bir kez çalıştır.
