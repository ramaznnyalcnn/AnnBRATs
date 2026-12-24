# Eksik MR sekanslarıyla beyin tümörü segmentasyonu

Bir hastanın dört MR sekansından (T1, T1c, T2, FLAIR) biri ya da birkaçı eksik olduğunda da beyin tümörünü bölütleyen
3B bir derin öğrenme modeli. PyTorch ile, BraTS 2023 verisinde geliştirildi.

**Kilitli test sonucu:** 188 çekimde, 15 sekans kombinasyonunun ortalamasında Dice **80,2**. Karşılaştırdığımız 3B
U-Net'ten **2,9 puan** yüksek (%95 GA 2,5–3,3) ve 15 kombinasyonun hepsinde önde.

> **English summary.** Brain tumor segmentation that still works when any of the four MRI sequences is missing. We
> trained one 3D U-Net expert per sequence and merged their encoders with a general model into a 45.1M-parameter hybrid.
> On a locked BraTS 2023 test split (188 scans) it reaches a mean Dice of 80.2 over all 15 sequence combinations, 2.9
> points above the 3D U-Net baseline. The code comments and documents are in Turkish.

![Bir doğrulama hastasında taban ve hibrit modelin çıktıları](final-rapor/sekil-ornek-segmentasyon.png)

*Tek bir doğrulama hastası. Yeşil: ödem, kırmızı: nekroz, sarı: kontrast tutan tümör. Hasta, sonuca göre değil önceden
belirlenmiş bir kuralla seçildi; T1c yokken hibrit bu hastada tabanın gerisinde kalıyor.*

## Problem

Tümör segmentasyonu modelleri genellikle dört sekansın hepsini bekler. Klinikte ise çekim protokolü, hasta hareketi ya da
kontrast madde kullanılamaması yüzünden sekanslar eksik kalabiliyor. Dört sekansla eğitilen bir modelin başarısı bu
durumda belirgin biçimde düşüyor. Amacımız, eldeki sekanslar ne olursa olsun çalışan tek bir model kurmaktı.

## Nasıl yaptık?

### 1. Eksik sekansı tahmin etmeyi denedik

Eldeki sekanslardan eksik olanın bölgesel yoğunluğunu ve belirsizliğini tahmin eden bir Transformer eğittik. Model kendi
görevini öğrendi: 28 koşulun 28'inde konum ortalamasına dayanan referansı geçti.

### 2. Bu tahminin segmentasyona yaramadığını gördük

Tahminleri 3B U-Net'e ek kanal olarak verince Dice 75,6'dan 72,0'a düştü. Tahmin yerine gerçek değerleri verdiğimizde bile
sonuç tabanın altında kaldı, yani sorun tahminin kalitesi değildi. Bu yolu bıraktık ve tahmin kullanmayan 3B U-Net'i
taban model yaptık.

### 3. Sekans uzmanlarını tek modelde birleştirdik

Taban modelden başlayarak her sekans için, yalnız o sekansı gören ayrı bir uzman eğittik. Uzmanlar tek sekans
verildiğinde tabanı 3–5 puan geçti. Ardından dört uzmanın kodlayıcısını ve taban modeli tek bir hibrit modelde
birleştirdik.

![Hibrit modelin yapısı](final-rapor/sekil-hibrit-mimari.png)

- **Füzyon:** Beş çözünürlük seviyesinin her birinde yalnız eldeki sekansların özellikleri ortalanıyor. En alt seviyede
  sekanslar arası dikkat (attention) var.
- **Beşinci kol:** Taban modelin kodlayıcısı, eldeki bütün sekansları birlikte görerek ortalamaya her zaman katılıyor.
- **Yardımcı kayıp:** Eğitimde eldeki sekanslardan rastgele biri tek başına da çözülüyor. Böylece model baskın sekansa
  yaslanıp diğerlerini ihmal etmiyor.
- **Eğitim:** RTX 4050 (6 GB) dizüstü ve Kaggle'daki T4 GPU'lar.

## Sonuçlar

Kilitli test, özgün 240 × 240 × 155 ızgarada Dice (%). WT: tüm tümör, TC: tümör çekirdeği, ET: kontrast tutan tümör.

| Model | Parametre | WT | TC | ET | Ortalama |
|---|---:|---:|---:|---:|---:|
| Taban 3B U-Net (`B-devam`) | 12,7 M | 86,9 | 79,1 | 65,9 | 77,3 |
| Hibrit, beşinci kol yok (`U-Hibrit`) | 37,1 M | 88,2 | 80,8 | 68,0 | 79,0 |
| **Hibrit (`U-Hibrit-B`)** | 45,1 M | **88,7** | **82,1** | **69,7** | **80,2** |

Kazanç, eldeki sekans azaldıkça büyüyor:

| Eldeki sekans sayısı | Taban | Hibrit | Fark |
|---|---:|---:|---:|
| 1 | 69,7 | 73,9 | +4,3 |
| 2 | 77,6 | 80,5 | +3,0 |
| 3 | 82,4 | 84,2 | +1,8 |
| 4 | 86,0 | 87,0 | +1,0 |

Farklar yuvarlanmamış değerlerden hesaplandı.

### Ölçümü nasıl güvenilir tuttuk?

- 1.251 çekim (1.133 hasta) **hasta düzeyinde** bölündü: 878 eğitim, 185 doğrulama, 188 test. Aynı hastanın iki çekimi
  farklı bölümlere düşmüyor.
- Bütün seçimler doğrulamada yapıldı. Test bölümü en sonda, **bir kez** ölçüldü.
- Her çekim 15 sekans kombinasyonunun hepsinde ayrı ayrı ölçüldü. Güven aralıkları hasta düzeyinde eşleştirilmiş
  bootstrap ile hesaplandı.

### Sınırlar

- Model bütün beyni yaklaşık 1,9 mm'lik voksellerle görüyor. Özgün 1 mm çözünürlükte çalışan güncel yöntemler yaklaşık
  83 Dice bildiriyor; veri bölmeleri farklı olduğu için bu yalnız kaba bir karşılaştırma.
- Hibrit, tabandan daha büyük ve daha uzun eğitildi. Kazancın ne kadarının yöntemden geldiğini ayrıca ölçmedik.
- Her model tek tohumla (seed) eğitildi, HD95 hesaplanmadı.
- Bu bir ders projesidir, klinik kullanım için değildir.

## Depo yapısı

| Yol | İçerik |
|---|---|
| [`codebase/AnnBRATs-final.ipynb`](codebase/AnnBRATs-final.ipynb) | **Buradan başlayın.** Bütün sonuçlar ve örnek çıkarım, çıktılarıyla birlikte |
| [`final-rapor/AnnBRATs-final-raporu.docx`](final-rapor/AnnBRATs-final-raporu.docx) | Yöntemin ve deneylerin ayrıntılı raporu |
| `codebase/A-asama1.ipynb` | 1. adım: eksik sekansı tahmin eden Transformer |
| `codebase/asama2_*.py` | 2. adım: veri, 3B U-Net, eğitim ve değerlendirme |
| `codebase/asama3_uzman.py`, `asama3_hibrit.py` | 3. adım: sekans uzmanları ve hibrit model |
| `codebase/asama3_olc15.py` | 15 kombinasyonun ölçümü ve kilitli test |
| `codebase/asama3_bilgi_matrisi.py` | Ek deney: bir sekans diğerleri hakkında ne söylüyor? |
| `codebase/sonuclar/` | Ölçüm tabloları ve eğitim geçmişleri |
| [`docs/`](docs/) | Deney planları, test protokolü ve [literatür karşılaştırması](docs/literatur-karsilastirma.md) |

## Çalıştırma

Sonuçlara bakmak için veri ya da GPU gerekmez. Defterin 1–11. bölümleri depodaki tabloları okur:

```bash
git clone https://github.com/ramaznnyalcnn/AnnBRATs.git
cd AnnBRATs
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook codebase/AnnBRATs-final.ipynb
```

- **Model ağırlıkları:** [Releases sayfasında](https://github.com/ramaznnyalcnn/AnnBRATs/releases/tag/agirliklar-v1).
  Dosyaların nereye konacağı [`docs/TEST.md`](docs/TEST.md) içinde.
- **Eğitim:** [`codebase/KURULUM.md`](codebase/KURULUM.md) yerel GPU kurulumunu anlatır. Oradaki hazır Kaggle veri setleri
  özeldir.

## Veri

BraTS 2023 Adult Glioma (ASNR-MICCAI) verisi kullanım koşulları gereği bu depoda yoktur. Veriye
[Synapse](https://www.synapse.org/brats2023) üzerinden başvurulur.

## Ekip

Yapay Sinir Ağları dersinin dönem projesi olarak, Güz 2026'da ekip çalışmasıyla geliştirildi. Depoya katkıda bulunanlar:
[ramaznnyalcnn](https://github.com/ramaznnyalcnn) ve [aydubuk](https://github.com/aydubuk).

## Kaynaklar

- Baid U. ve ark. (2021). *The RSNA-ASNR-MICCAI BraTS 2021 benchmark on brain tumor segmentation and radiogenomic
  classification.* arXiv:2107.02314
- Zhou T. ve ark. (2020). *Brain tumor segmentation with missing modalities via latent multi-source correlation
  representation.* MICCAI 2020. arXiv:2003.08870
- Isensee F. ve ark. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.*
  Nature Methods 18, 203–211

Kaynakların tamamı final raporundadır.
