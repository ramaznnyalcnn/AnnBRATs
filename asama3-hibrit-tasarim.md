# Aşama 3: uzmanları bağlama (hibrit model) ve kayıp tasarımı
28 Kasım 2026. Bu tasarım literatür taramasına dayanıyor; kaynaklar en altta.

## 1. Literatür ne yapıyor?

| Yöntem | Kodlayıcılar | Nerede ve nasıl birleştiriyor | Kayıp | 15 kombinasyon ort. (WT / TC / ET) |
|---|---|---|---|---|
| HeMIS (2016) | Sekans başına ayrı | Eldeki sekansların özelliklerinin **ortalaması + varyansı** | Seg. | BraTS18: 74.1 / 62.6 / 46.1 |
| RFNet (ICCV 2021) | Sekans başına ayrı | **Bölgeye duyarlı**: her tümör bölgesi için hangi sekansın ne kadar önemli olduğu öğreniliyor | Birleşik çıktı + **sekans başına yardımcı çıktı** (ortak çözücü) + derin gözetim | (makale okunamadı) |
| mmFormer (MICCAI 2022) | Sekans başına ayrı + sekans içi Transformer | Atlama bağlantılarında birleştirme (concat), darboğazda sekanslar arası Transformer. Eksik sekans sıfırla maskeleniyor | Σ sekans başına yardımcı + derin gözetim + çıktı, hepsi ağırlık 1. Yardımcı kayıp çıkarılınca ET 59.9'dan 55.8'e düşüyor | BraTS18: 82.9 / 73.0 / 59.9 |
| ShaSpec (CVPR 2023) | Ortak + sekansa özel | Darboğazda. Eksik sekansın yerine ortak özelliklerin ortalaması konuyor | Dice + 0.1·hizalama (L1) + 0.02·sekans sınıflama | BraTS18: 85.9 / 77.5 / 61.6 |
| UniME (2026) | Ortak ViT + sekans başına ayrı CNN | Her ölçekte maskele, birleştir, konv + kanal dikkati | Ana + Σ yardımcı + derin gözetim (Dice + CE) | BraTS23: 90.4 / 84.5 / 75.6 |
| **LASSNet (2026)** | Sekans başına ayrı | Üst katmanlarda **sayıya göre normalize edilmiş ortalama + erişim vektörüne bağlı kanal kapısı**; darboğazda sekanslar arası ilişki modeli (sıfırdan başlayan artık) | Aşağıda | BraTS23 ort. 83.2 |

**LASSNet'in kaybı en ayrıntılı tarif edilen kayıp:**
`L = L_seg(birleşik) + Σ_m L_seg(yardımcı_m) + Σ_j L_seg(derin_j) + 0.2·L_ET(Tversky, α = 0.3, β = 0.7) + 0.2·L_kapı + 0.2·L_tutarlılık`
- **L_tutarlılık:** her iki adımda bir, modelin 4 sekanslı tahmini (gradyansız) eksik sekanslı tahminine öğretmenlik ediyor: KL(sg(p_tam) ‖ p).
- **Tversky:** ET'de kaçırmayı (FN), yanlış alarmdan (FP) daha ağır cezalandırıyor. Gerekçeleri de bizim sorunumuz: T1c yokken ET kaçırılıyor.
- **Eğitim:** her örnekte 15 kombinasyondan biri eşit olasılıkla seçiliyor.

**Uyarı (CoReFuse-Med 2026):** birleşik modeller "açgözlü kısayola" kayıyor. Gradyanın çoğu baskın sekanstan geliyor, zayıf sekansların kodlayıcıları az öğreniyor. Bir örnekte 3 sekansı birleştirmek tek T1'den kötü sonuç verdi. Sekans başına yardımcı kayıp bunun ilacı: her kodlayıcıya kendi gradyanı gelir.

**Ortak sonuç:** sekans başına kodlayıcı, eksik sekansı maskeleyip eldekilerin ortalamasını alan bir birleştirme, sekans başına yardımcı kayıp ve derin gözetim. Bunlar hemen her yüksek skorlu yöntemde var. Tam sekanslı tahminden öz-damıtma ve ET'ye özel kayıp son yılların eklemeleri.

## 2. Bizim tasarımımız: "U-Hibrit"

### Yapı
```
T1   → Kodlayıcı_1 (U1-tam'dan)  ─┐
T1c  → Kodlayıcı_4 (U4-tam'dan)  ─┤  her seviyede (5 seviye):
T2   → Kodlayıcı_2 (U2-tam'dan)  ─┼─→ maskeli ortalama → erişim kapısı → ortak çözücü (B-devam'dan) → WT/TC/ET
FLAIR→ Kodlayıcı_3 (U3-tam'dan)  ─┘   darboğazda: sekanslar arası ilişki (sıfırdan başlayan artık)
```
1. **Kodlayıcılar:** her biri kendi uzmanından gelir. Girdi biçimi uzmanınkiyle birebir aynı: 8 kanal, yalnız kendi sekansı dolu. Böylece önceden öğrenilenler kaybolmaz.
2. **Birleştirme, her seviyede:**
   - **Maskeli ortalama:** F = Σ a_m·F_m / max(Σ a_m, 1). Burada a_m, sekans varsa 1, yoksa 0. Eksik sekans hiç katkı vermez, ölçek de sekans sayısından bağımsız olur.
   - **Erişim kapısı:** g = σ(MLP([GAP(F); a])), sonra F ← F·(1 + g′). g′ sıfırdan başlar; yani başlangıçta kapı yok ve sonuç saf ortalama.
   - **Darboğazda ilişki modülü:** 4 sekans tanımlayıcısı arasında maskeli dikkat. Çıkışı γ = 0 ile başlayan bir artık.
3. **Çözücü:** B-devam'ın çözücüsü.

**Neden çalışmalı?** Dört uzman da B-devam'dan başlayıp düşük öğrenme oranıyla 30 epoch eğitildi. Özellik uzayları hâlâ B'ninkine yakın. Bu yüzden ortalamaları, B'nin çözücüsünün anlayacağı bir şey. Sıfırdan başlayan kapılar ve artıklar sayesinde model ilk adımda "uzmanların ortalaması + B'nin çözücüsü" olarak başlar ve oradan iyileşir. Bizim avantajımız bu: literatür bunu sıfırdan 600–1700 epoch'ta öğreniyor.

### Kayıp
Bölgeler bizde sigmoid (WT, TC, ET iç içe), LASSNet'te softmax sınıfları. Bu yüzden terimleri ona göre uyarlıyoruz:

`L = L_seg(birleşik) + λ_yrd · L_seg(yardımcı_m*) + 0.2 · L_ET + 0.2 · L_tut`

| Terim | Ne | Neden |
|---|---|---|
| L_seg | Mevcut Dice + BCE, derin gözetimli (`derin_kayip`) | Aşama 2 ile aynı ve tutarlı |
| L_seg(yardımcı_m*) | Her adımda eldeki sekanslardan **rastgele biri** seçilir. O kodlayıcının özellikleri tek başına aynı çözücüden geçirilir. λ_yrd = 1 | Her uzman uzman kalır, açgözlü kısayol engellenir. Dördü yerine birini seçmek bellek ve süre kazandırır |
| L_ET | Tversky, yalnız ET kanalında, α = 0.3 (FP), β = 0.7 (FN) | ET'de kaçırma bizim en büyük kaybımız |
| L_tut | Her iki adımda bir: aynı hastanın 4 sekanslı tahmini (gradyansız) → eksik sekanslı tahmine BCE(p, sg(p_tam)) | Ayrı öğretmen gerekmeden öz-damıtma. Tam sekanslı bilgiyi ("halka nerede") eksik duruma taşır |

### Eğitim
- **Gizleme:** Aşama 2'nin dağılımı (k = 0, 1, 2, 3 için %10/%30/%30/%30). Böylece B ile kıyas adil olur. Literatürün tercihi, 15 kombinasyondan eşit seçmek; tek sekans payı ikisinde de yakın (%27 ile %30).
- **İki evre:**
  1. **Isınma (3 epoch):** kodlayıcılar dondurulur, yalnız birleştirme ve çözücü eğitilir. Böylece rastgele başlayan katmanlar uzmanları bozmaz.
  2. **Ortak ince ayar:** her şey açılır. Kodlayıcıların öğrenme oranı çözücününkinin ¼'ü (UniME'nin katman bazlı lr azaltma fikri). En fazla 100 epoch (Kaggle kotasına göre), sabır 10, poly lr. Optimizer SGD, Aşama 2 ile aynı.
- **Doğrulama:** Aşama 2'deki gibi her çekime bir sabit gizleme. Ayrıca bitince 15 kombinasyonun hepsinde TTA-8.
- **Geçmesi gereken çizgiler:**
  - B-devam doğrulama: 0.7636.
  - Uzman + B karışımı (2. seviye; U1 ölçümünde ölçülecek).

### Bellek ve süre
- 4 kodlayıcı ve iki çözücü geçişi (birleşik + yardımcı), 2 adımda bir de tutarlılık geçişi yapılıyor. Bu, B'nin yaklaşık 3–4 katı hesap demek.
- 6 GB'lık RTX 4050'ye yığın 2 ile sığmaz. Seçenekler:
  - **Kaggle T4, 16 GB (önerilen):** yığın 2, ~15–20 dk/epoch, 30 epoch ≈ 8–10 saat. Tek oturuma sığar, `son.pt`'den sürdürülebilir.
  - **Yerel:** yığın 1 + gradyan checkpoint. Yavaş, ama sınama için yeter.

### B kolu (29 Kasım eki: U-Hibrit-B)
- `genel=true` ile B-devam'ın 8 kanallı kodlayıcısı 5. kol olur. Eldeki sekansların hepsini birlikte görür (Aşama 2 girişi: gizliler sıfır + erişim kanalları).
- Her seviyede ortalamaya her zaman açık bir üye olarak girer: F = (Σ a_m F_m + F_B) / (Σ a_m + 1).
- Literatürdeki karşılığı ShaSpec / UniME'deki "ortak + sekansa özel" kodlayıcı ayrımı: uzmanlar sekansa özel bilgiyi, B sekanslar arası birlikte okumayı taşır.
- Yardımcı kayıp B'siz hesaplanır (uzmanlar uzman kalsın); öğretmen geçişinde B de 4 sekansı görür. +7.95 M parametre.
- Kaggle: GPU0 U-Hibrit-B, GPU1 U-Hibrit (B'siz). Aynı oturumda B kolunun katkısı doğrudan ölçülür; yardımcı kayıp ablasyonu sonraya kaldı.

## 3. Ölçülecekler
1. 15 kombinasyonun hepsinde U-Hibrit, B-devam ve 2. seviye karışım (TTA-8, hasta düzeyinde önyükleme).
2. Ablasyon. Her biri tek bir terimi kaldıran kısa koşular:
   - yardımcı kayıp yok,
   - Tversky yok,
   - tutarlılık yok,
   - kapı yok (saf ortalama).
3. Tek sekans satırı ayrıca, özellikle T1 ve T2 (en zayıf olanlar).

## Kaynaklar
- RFNet: https://openaccess.thecvf.com/content/ICCV2021/html/Ding_RFNet_Region-Aware_Fusion_Network_for_Incomplete_Multi-Modal_Brain_Tumor_Segmentation_ICCV_2021_paper.html
- mmFormer: https://arxiv.org/abs/2206.02425
- ShaSpec: https://arxiv.org/abs/2307.14126
- UniME: https://arxiv.org/abs/2604.22177
- LASSNet: https://arxiv.org/abs/2609.06733
- IM-Fuse (MICCAI 2025): https://papers.miccai.org/miccai-2025/0437-Paper0747.html
- CoReFuse-Med (füzyonun bozduğu durumlar): https://arxiv.org/abs/2609.10261
- AdaMM (damıtma): https://arxiv.org/abs/2509.15017
- MST-KDNet (damıtma): https://arxiv.org/abs/2507.22626
- Eksik sekans literatür listesi: https://github.com/han-liu/awesome-missing-modality-for-medical-images
