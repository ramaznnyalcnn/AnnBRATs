# Bizimkine benzer koşullardaki makaleler: BraTS 2023, eksik sekans, 15 kombinasyon
29 Kasım 2026. Tablolar makalelerin PDF metninden okundu; sütun–kombinasyon eşleşmesi tutarlılık denetimiyle doğrulandı (ör. ET'nin yalnız T1c'li sütunlarda yüksek olması).

## 1. Koşullar: biz ve onlar

| | **Biz** | IM-Fuse (MICCAI 2025) | PMTM (2026) | UniME (2026) | LASSNet (2026) |
|---|---|---|---|---|---|
| Veri | BraTS 2023 GLI, 1251 | BraTS 2023 GLI, 1251 | aynı | aynı | aynı |
| Bölme (eğitim / doğrulama / test) | 878 / 185 / 188 çekim, hasta düzeyinde | %70 / 10 / 20, **listeler herkese açık** | 875 / 125 / 251, **IM-Fuse listeleri** | %70 / 10 / 20 | 875 / 125 / 251 |
| Giriş | **Bütün beyin 243 mm küp → 128³'e küçültülmüş (1.9 mm)** | 128³ kırpma, özgün 1 mm | 128³ kırpma, 1 mm, kayan pencere | 96³ kırpma | 128³ kırpma |
| Model | Düz 3B U-Net, 12.7 M (hibrit 37–45 M) | Mamba füzyonu, ~47 M | sekans kodlayıcıları + bellek | ViT + sekans CNN'leri | sekans kodlayıcıları |
| Eğitim | ~80–110 epoch, SGD | 1000 epoch, RAdam | 200 epoch | 600 × 250 iterasyon (2 evre) | 1680 epoch |
| Gizleme | k = 0/1/2/3 için %10/30/30/30 | rastgele | 15 kombinasyondan eşit | rastgele | 15'ten eşit |
| GPU | RTX 4050 6 GB + Kaggle T4 | L40S 48 GB | A6000 48 GB | RTX 6000 Blackwell | RTX 4090 |
| Raporlanan küme | **doğrulama** (en iyi epoch da burada seçildi) | test | test | test | test |

**Hiçbir makale bizim koşulumuzda değil.** Hepsi özgün çözünürlükte (1 mm) kırpılmış küplerle çalışıyor. Biz ise bütün beyni 1.9 mm'ye indiriyoruz. Bu fark özellikle ince yapıları (ET) ve sınırları (WT) etkiliyor. Hesap bütçeleri de bizimkinin 10–20 katı.

## 2. Aynı yöntem, farklı makale: protokol farkı ne kadar büyük?

| Yöntem (15 kombinasyon ort., WT / TC / ET) | Kendi makalesinde ya da IM-Fuse kıyas tablosunda | Başka bir makalenin tablosunda |
|---|---|---|
| mmFormer | 90.0 / 84.7 / 73.6 (IM-Fuse, 1000 epoch) | 87.5 / 78.5 / 66.1 (UniME) · 87.45 / 79.42 / 66.21 (PMTM, 200 epoch) |
| IM-Fuse | 90.2 / 85.5 / 74.3 (kendi) | 87.08 / 79.01 / 61.70 (Zou ve ark., PMTM'de aktarılan) |
| mmFormer, yalnız T1 | 82.8 / 73.6 / 54.7 (IM-Fuse) | 77.07 / 65.00 / 39.05 (UniME) |

**Aynı yöntemin skoru, makaleden makaleye ET'de 7–15 puan oynuyor.** Bu yüzden makaleler arası kıyas ancak kaba bir yer tespitidir. Gerçek kıyas için aynı bölme ve aynı ölçüm gerekiyor.

## 3. 15 kombinasyon ortalaması

| Model | WT | TC | ET | Not |
|---|---|---|---|---|
| **Bizim B (e77, TTA-8)** | **84.5** | **76.1** | **64.9** | doğrulama, 128³ ızgarada |
| HeMIS (UniME tablosu) | 59.8 | 40.4 | 37.4 | |
| U-HVED (UniME / IM-Fuse) | 83.8 / 83.5 | 71.4 / 73.7 | 58.4 / 59.8 | |
| RFNet (UniME) | 87.6 | 79.2 | 66.9 | |
| mmFormer (UniME / PMTM / IM-Fuse) | 87.5 / 87.5 / 90.0 | 78.5 / 79.4 / 84.7 | 66.1 / 66.2 / 73.6 | |
| M3AE (UniME) | 89.0 | 83.0 | 73.2 | |
| IM-Fuse (kendi) | 90.2 | 85.5 | 74.3 | |
| PMTM | 87.7 | 82.7 | 71.0 | |
| LASSNet | 90.5 | 85.5 | 73.6 | |
| UniME | 90.4 | 84.5 | 75.6 | şu an en yüksek |

**Yerimiz:**
- TC ve ET'de, UniME ve PMTM protokolündeki RFNet/mmFormer düzeyindeyiz (TC ~78–79, ET ~66). WT'de 3 puan gerideyiz.
- WT farkı büyük olasılıkla çözünürlükten: tümör sınırı 1.9 mm'de kabalaşıyor.
- En iyi yöntemlerin (UniME, LASSNet, IM-Fuse) 6–11 puan altındayız.
- Hibrit (U-Hibrit-B) bu farkı kapatmayı hedefliyor.

## 4. Tek sekans: uzmanlarımız ve literatür (WT / TC / ET)

| Sadece… | **Bizim uzman** | B-devam | mmFormer (UniME tablosu) | M3AE (UniME) | UniME | mmFormer (IM-Fuse tablosu) | IM-Fuse |
|---|---|---|---|---|---|---|---|
| T1 | **78.9 / 67.4 / 49.7** | 73.8 / 62.4 / 43.8 | 77.1 / 65.0 / 39.1 | 80.3 / 71.6 / 54.0 | 83.1 / 73.4 / 55.4 | 82.8 / 73.6 / 54.7 | 83.0 / 75.4 / 56.3 |
| T2 | **86.5 / 71.3 / 55.6** | 84.2 / 65.8 / 48.7 | 85.9 / 65.8 / 46.6 | 87.6 / 74.2 / 58.7 | 89.2 / 75.7 / 61.1 | 88.5 / 74.5 / 58.3 | 88.7 / 76.5 / 59.6 |
| FLAIR | **90.2 / 71.8 / 54.8** | 89.1 / 68.0 / 50.5 | 89.3 / 64.7 / 42.0 | 91.0 / 74.1 / 57.1 | 91.9 / 77.0 / 60.0 | 91.4 / 78.3 / 58.8 | 91.8 / 78.8 / 59.5 |
| T1c | **78.8 / 86.8 / 80.9** | 73.4 / 82.7 / 78.2 | 77.1 / 84.7 / 79.8 | 80.8 / 88.0 / 84.0 | 84.5 / 90.1 / 87.0 | 83.7 / 89.2 / 84.1 | 83.7 / 90.5 / 83.5 |

**Gözlemler:**
- **Uzmanlarımız, UniME protokolündeki mmFormer'ı dört sekansın dördünde de geçiyor.**
  - En çok ET'de: T1'de +10.6, T2'de +9.0, FLAIR'de +12.8 puan.
  - Bunu 1.9 mm çözünürlükte ve 12.7 M parametreyle yapıyorlar.
- En iyilerin (UniME, IM-Fuse) **2–6 puan altındayız.** En büyük fark T1c'nin WT'sinde (78.8'e karşı 84.5) ve T1'in WT'sinde (78.9'a karşı 83.1).
- **Tek sekansta ET'nin T1c dışında 0.50–0.61'de kalması herkes için geçerli.** En iyi yöntem bile yalnız T1 ile 55.4 alıyor. Bu, bilginin fiziksel olarak o sekansta olmamasından kaynaklanıyor; bizim U1'imiz (49.7) bu sınırın yakınında.

## 5. Gerçekten adil kıyas için ne gerekir?

1. **IM-Fuse bölmesi** (`github.com/AImageLab-zip/IM-Fuse`): PMTM gibi bu listeyi kullanırsak sayılarımız IM-Fuse tablosundaki 9 yöntemle doğrudan kıyaslanabilir olur.
   - Ama bizim eğitim setimiz onların test hastalarını içeriyor olabilir. Bu yüzden ya o bölmeyle yeniden eğitmek gerekir ya da yalnız iki bölmede de test olan hastalarda ölçmek.
2. **Özgün ızgarada Dice:** sayılarımız 128³'te ölçülüyor, makaleler özgün çözünürlükte ölçüyor. Kilitli test kodumuz özgün 240×240×155 ızgarada da ölçebiliyor (`asama2_degerlendirme.py test`). Bunun için BraTS zip'i gerekiyor.
3. **Test setinde bir kez:** bizim sayılarımız doğrulamada, onlarınki testte.

## Kaynaklar
- IM-Fuse (MICCAI 2025): https://papers.miccai.org/miccai-2025/0437-Paper0747.html · bölme listeleri: https://github.com/AImageLab-zip/IM-Fuse
- PMTM: https://arxiv.org/abs/2610.26457
- UniME: https://arxiv.org/abs/2604.22177 · kod: https://github.com/Hooorace-S/UniME
- LASSNet: https://arxiv.org/abs/2609.06733
- D3Seg: https://arxiv.org/abs/2605.22249 (IM-Fuse kıyas tablosunu ve test protokolünü kullanıyor)
- BraSyn 2023 (BraTS 2023 GLI, tek eksik sekans, sentez yarışması): https://arxiv.org/abs/2305.09011
