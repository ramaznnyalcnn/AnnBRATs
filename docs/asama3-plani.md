# Aşama 3: sekans uzmanları ve hibrit model (plan ve sonuçlar, 1 Aralık 2026)

Bu belge Aşama 2'den sonra varılan sonucu, Aşama 3'ün planını ve şu ana kadarki sonuçları özetliyor. Hibrit modelin
mimari ve kayıp ayrıntıları `asama3-hibrit-tasarim.md` dosyasında, ilk uzmanın (T1) planı ise
`asama3-t1-uzman-plani.md` dosyasında.

Aksi belirtilmedikçe sayılar **doğrulama setinde** (185 çekim, 170 hasta); en iyi epoch'lar da bu sette seçildi.
Kilitli test (188 çekim) en sonda bir kez ölçüldü; sonuçları §5'in sonunda.

## 1. Aşama 2'den çıkan sonuç

| Model | En iyi epoch | Doğrulama ort. (eğitim sırasında, TTA'sız) | 15 kombinasyon, TTA-8 |
|---|---|---|---|
| B (Kaggle) | 77 | 0.7558 (WT .841 / TC .767 / ET .660) | 0.752 |
| B-mu (Kaggle) | 78 | 0.7264 | 0.716 |
| B-mu-sigma (yerel) | 80 | 0.7301 | 0.718 |
| **B-devam** (B'nin sürdürülmesi, lr 0.002, sabır 13) | 110 | **0.7636** | 0.762 |

**Aşama 1 net katkı sağlamadı.** Gözlemlerimiz:
- μ, 32³ ızgarada kaba bir bölgesel ortalama. Tümörün sınırı ve iç yapısı hakkında bilgi taşımıyor.
- B, gizli sekans olmayan durumda bile (μ gerçek değerine eşitken) en iyi model. Yani μ kanalı modelin dikkatini dağıtıyor.
- Kâhin ablasyonu (gizli μ = gerçek bölgesel ortalama) B-mu'ya yalnız +0.021 kazandırıyor ve B-mu yine B'nin altında kalıyor. Yani Aşama 1 kusursuz olsaydı da yetmeyecekti.
- B-mu-sigma, σ'yı yalnızca "bu sekans gizli" işareti olarak kullanıyor.
- Doz–yanıt: Aşama 1 hatası ile Dice kazancı arasındaki sıra korelasyonu ≈ 0.

**En büyük kayıp tek sekans durumunda.** B (e77), yalnız tek sekans verildiğinde (TTA-8, hasta düzeyinde):

| Sadece… | B | B-mu | B-mu-sigma |
|---|---|---|---|
| T1 | 0.582 | 0.485 | 0.506 |
| T2 | 0.651 | 0.588 | 0.599 |
| FLAIR | 0.685 | 0.636 | 0.633 |
| T1c | 0.774 | 0.753 | 0.746 |

## 2. Fikir

Eksik sekansı tahmin etmeye çalışmak yerine **her sekansı ayrı ele almak**:
1. **Dört uzman** (U1 T1, U2 T2, U3 FLAIR, U4 T1c). Her biri yalnız kendi sekansıyla segmentasyon yapmayı öğreniyor.
2. **Hibrit model.** Uzmanların kodlayıcılarını ve B'yi tek bir modelde birleştiriyor; 15 kombinasyonun hepsinde çalışıyor.

2024–2026'nın yüksek skorlu yöntemleri de aynı yolda: sekans başına kodlayıcı, eksik sekansı maskeleyen birleştirme ve
sekans başına yardımcı kayıp (mmFormer, ShaSpec, UniME, LASSNet). Kaynaklar tasarım belgesinde.

## 3. Uzmanlar (U1–U4)

- **Başlangıç:** B-devam e110. Girdi B'nin 8 kanalı; yalnız kendi sekansı dolu, erişim maskesi sabit.
- **Eğitim:** 878 eğitim çekiminin hepsi, her örnekte diğer üç sekans gizli. Ayarlar:
  - SGD Nesterov, lr 0.002 (poly),
  - en fazla 40 epoch, sabır 10.
- **Model seçimi:** doğrulamada, aynı tek sekans görünümüyle.
- **Ölçüm:** yalnız o sekans açıkken TTA-8. B-devam ile hasta düzeyinde eşleştirilmiş önyüklemeyle kıyaslanır. B-devam ile ağırlıklı karışımlar (0.25 / 0.5 / 0.75) da ölçülür.
- **Çapraz eğitim yapılmadı.** Uzmanlar B-devam'dan başladığı için yarılara bölünemezler (B bütün eğitim setini gördü).
  - Buna gerek de yok: uzmanların çıktısı başka bir modele hazır girdi olarak verilmiyor (Aşama 1'deki μ gibi). Hibrit, kodlayıcıları parça olarak alıp uçtan uca yeniden eğitiyor.
  - Bu yüzden `asama3-t1-uzman-plani.md`'deki U1-A/U1-B adımı atlandı.

### Sonuçlar: yalnız tek sekans verildiğinde (TTA-8, 170 hasta)

| Sadece… | B-devam | Uzman | Fark [%95 GA] | En iyi karışım |
|---|---|---|---|---|
| T1 | 0.600 (WT .738 / TC .624 / ET .438) | **0.653** (WT .789 / TC .674 / ET .497), U1 e23 | +0.053 [+0.040, +0.067] | 0.651 (w = 0.75) |
| T2 | 0.662 (WT .842 / TC .658 / ET .487) | **0.711** (WT .865 / TC .713 / ET .556), U2 e36 | +0.049 [+0.037, +0.062] | 0.710 (w = 0.75) |
| FLAIR | 0.692 (WT .891 / TC .680 / ET .505) | **0.722** (WT .902 / TC .718 / ET .548), U3 e32 | +0.030 [+0.022, +0.039] | 0.719 (w = 0.75) |
| T1c | 0.781 (WT .734 / TC .827 / ET .782) | **0.822** (WT .788 / TC .868 / ET .809), U4 e36 | +0.041 [+0.030, +0.052] | 0.820 (w = 0.75) |

- Dört uzman da genel modeli açık farkla geçiyor (hepsinde p < 0.0001).
- T1, T2 ve FLAIR'de kazanç en çok ET'de (+0.059, +0.069, +0.043). T1c'de ise en çok WT'de (+0.054), çünkü T1c ET'yi zaten iyi gösteriyor.
- B-devam ile karıştırmak hiçbir oranda uzmanı geçmiyor. Tek sekans durumunda genel model uzmana yeni bilgi katmıyor.
- Uzmanlaşmanın getirisi (+0.03–0.05), B'yi 30 epoch daha eğitmenin tek sekansta getirdiğinin (+0.01–0.02) yaklaşık 3 katı.

## 4. Hibrit model

Ayrıntılar `asama3-hibrit-tasarim.md` dosyasında. Kısaca:

```
T1    → U1 kodlayıcısı ─┐
T1c   → U4 kodlayıcısı ─┤   5 seviyenin her birinde:
T2    → U2 kodlayıcısı ─┼─→ maskeli ortalama → erişim kapısı → B-devam çözücüsü → WT/TC/ET
FLAIR → U3 kodlayıcısı ─┤   darboğazda: sekanslar arası dikkat (sıfırdan başlayan artık)
eldekilerin hepsi → B-devam kodlayıcısı ─┘   (yalnız U-Hibrit-B'de; ortalamaya her zaman açık üye)
```

- **Birleştirme:** F = (Σ a_m F_m + F_B) / (Σ a_m + 1). Burada a_m, sekans varsa 1, yoksa 0. B kolu olmayan sürümde F_B terimi ve +1 yok.
- **Kayıp:** `L = L_seg(birleşik) + 1.0 · L_seg(yardımcı) + 0.2 · Tversky_ET(α 0.3, β 0.7) + 0.2 · BCE(birleşik, sg(4 sekanslı tahmin))`. Terimler:
  - **L_seg:** derin gözetimli Dice + BCE.
  - **Yardımcı:** her örnekte eldeki sekanslardan rastgele biri tek başına aynı çözücüden geçirilir, B'siz.
  - **Tutarlılık:** iki adımda bir hesaplanır.
- **Eğitim:**
  - İlk 3 epoch kodlayıcılar donuk.
  - Sonra kodlayıcıların lr'si çözücününkinin ¼'ü.
  - SGD, poly lr, en fazla 100 epoch, sabır 10.
  - Gizleme dağılımı Aşama 2 ile aynı.
- **Kaggle (T4 × 2, yığın 2):**
  - GPU0'da **U-Hibrit-B** (B kollu, ana aday), GPU1'de **U-Hibrit** (B'siz, kıyas). İkisi aynı oturumda koşuyor.
  - Oturumlar kalan haftalık kotaya göre zincirleniyor ve her oturum `son.pt`'den sürüyor.
- **Başlangıç noktası:** "uzmanların ortalaması + B çözücüsü". 2 çekimlik denemede doğrulama 0.838.

## 5. Sonuçlar (30 Kasım 2026)

**Eğitim:** U-Hibrit (B kolsuz) 26. epoch'ta zirve yapıp sabırla durdu (0.781). U-Hibrit-B sabırsız 100 epoch'a
kadar eğitildi; en iyi 70. epoch (0.791), 80–100 arası 0.785–0.790'da düz.

**15 kombinasyon, TTA-8, 170 hasta** (`codebase/sonuclar/asama3/olcum15-*`):

| | B-devam | U-Hibrit (e26) | **U-Hibrit-B (e70)** | Yönlendirme |
|---|---|---|---|---|
| 1 sekans | 68.4 | 71.6 | **72.3** | 72.7 |
| 2 sekans | 76.2 | 78.1 | **79.1** | 79.1 |
| 3 sekans | 81.5 | 82.2 | **83.1** | 83.1 |
| 4 sekans | 85.4 | 85.5 | **86.3** | 86.3 |
| **15 kombinasyon** | 76.2 | 78.0 (+1.8) | **78.8 (+2.7 [+2.3, +3.1])** | 78.9 |
| WT / TC / ET | 85.3 / 77.2 / 65.9 | 86.7 / 79.0 / 68.2 | 87.0 / 80.1 / 69.4 | 87.2 / 80.2 / 69.4 |

- U-Hibrit-B, 15 kombinasyonun hepsinde B-devam'dan yüksek. Yönlendirme = tek sekansta uzman, diğerlerinde hibrit.
- Literatürle karşılaştırma: `literatur-karsilastirma.md` ve final raporu §6. RFNet/mmFormer (77–78) üzerinde, en
  iyilerin (UniME, IM-Fuse, LASSNet; ~83) ~4 puan altında (doğrulama, 1.9 mm; makaleler test, 1 mm).
- Uyarı: U-Hibrit-B'nin U-Hibrit'e üstünlüğünün bir kısmı daha uzun eğitimden gelebilir (70'e karşı 26 epoch).

**Ek deney: bilgi matrisi** (`codebase/asama3_bilgi_matrisi.py`, `codebase/sonuclar/asama3/bilgi-matrisi`):
eksik sekansın uzman özellikleri, 28 (eldeki küme, hedef) çiftinde attention ile tahmin edildi.
- Tümörde R² ≈ 0.70, ET'de 0.72 (tek sekanstan bile 0.66–0.73); sağlam dokuda 0.17.
- Attention, yalnız aynı konuma bakan doğrusal modeli ortalama yalnız +0.007 R² geçiyor.
- Tahmin edilen özellik dondurulmuş hibrite verildiğinde Dice değişmiyor (76.1 → 76.0); gerçek özellik +0.8 veriyor.
  Tahmin edilebilen kısım zaten bilinen bilgi; değer katan kısım tahmin edilemeyen, sekansa özgü kısım.

**Yazıldı, koşulmadı:** açık sekansları ortalamadan önce birbirine baktıran çapraz dikkat (`asama3_hibrit.py`,
`capraz` ayarı).

**Kilitli test** (1 Aralık 2026, bir kez; Kaggle, tek T4; `codebase/sonuclar/asama3/test15`). 188 çekim, 170 hasta,
TTA-8, Dice özgün 240×240×155 ızgarada (128³ ile fark ≤ 0.04 puan):

| Açık sekans | B-devam | U-Hibrit | **U-Hibrit-B** | Yönlendirme |
|---|---|---|---|---|
| 1 sekans | 69.7 | 73.3 | **73.9 (+4.3 [+3.6, +4.9])** | 74.0 |
| 2 sekans | 77.6 | 79.2 | **80.5 (+3.0)** | 80.5 |
| 3 sekans | 82.4 | 82.8 | **84.2 (+1.8)** | 84.2 |
| 4 sekans | 86.0 | 85.5 | **87.0 (+1.0)** | 87.0 |
| **15 kombinasyon** | 77.3 | 79.0 (+1.7) | **80.2 (+2.9 [+2.5, +3.3])** | 80.2 |
| WT / TC / ET | 86.9 / 79.1 / 65.9 | 88.2 / 80.8 / 68.0 | 88.7 / 82.1 / 69.7 | 88.9 / 82.0 / 69.6 |

- Doğrulamadaki örüntü testte de görüldü: U-Hibrit-B 15 kombinasyonun hepsinde B-devam'dan yüksek, kazanç sekans
  azaldıkça büyüyor. İki model de testte doğrulamadan ~1–1.5 puan yüksek; aradaki fark aynı (+2.7 → +2.9).
- Testte tek sekansta uzman ile hibrit eşit (74.0 / 73.9); yönlendirme hibrite bir şey eklemiyor.

Talimat `TEST.md`; Kaggle yolu `codebase/kaggle-test/`. Final raporu (§5.6): `final-rapor/AnnBRATs-final-raporu.docx`.

**Bilinen sınır, ET'nin çözünürlüğü:** 243 mm'lik küp 128³'e indiriliyor (1.9 mm voksel); ET çoğu hastada 1–2 voksel
kalınlığında. Özgün çözünürlükte bir aşama (ör. ET için yerel iyileştirme) ileride değerlendirilebilir.

## 6. Dosyalar ve çalıştırma

| Yol | İçerik |
|---|---|
| `codebase/asama3_uzman.py` | `egit`: tek sekans uzmanı eğitimi; `olc`: tek sekans TTA-8 ölçümü, önyükleme, karışımlar |
| `codebase/asama3_hibrit.py` | U-Hibrit modeli ve eğitimi (`genel: true` → B kolu) |
| `codebase/kaggle-hibrit/` | Hibrit için Kaggle koşucusu, görev dosyası ve çekirdek ayarı |

```bash
# Uzman (ör. T1), B-devam'dan
python asama3_uzman.py egit --acik t1n --paket $PAKET --cikti sonuclar/asama3/U1-tam \
  --baslangic sonuclar/asama2/B-devam/en_iyi.pt --ayar '{"epoch": 40}'
# Ölçüm: yalnız T1, B-devam ile kıyas ve karışımlar
python asama3_uzman.py olc --acik t1n --paket $PAKET --cikti sonuclar/asama3/olcum-t1n \
  --modeller sonuclar/asama2/B-devam sonuclar/asama3/U1-tam --karisim
# Hibrit (kodlayıcı sırası t1n t1c t2w t2f)
python asama3_hibrit.py --paket $PAKET --cikti sonuclar/asama3/U-Hibrit-B \
  --kodlayicilar sonuclar/asama3/U1-tam sonuclar/asama3/U4-tam sonuclar/asama3/U2-tam sonuclar/asama3/U3-tam \
  --cozucu sonuclar/asama2/B-devam/en_iyi.pt --ayar '{"yigin": 2, "genel": true}'
```

**Ağırlıklar:**
- Uzmanların ve B-devam'ın ağırlıkları repoda değil, özel Kaggle veri setinde: `ayeglpekgz/brats-asama3-hibrit-girdi`.
- Aşama 3 kodu, Aşama 2 modüllerinin (`asama2_veri`, `asama2_model`, `asama2_egitim`) yalnız ortak işlevlerini kullanıyor.
