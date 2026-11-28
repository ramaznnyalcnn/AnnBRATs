# Aşama 3 — Sadece T1 uzmanı (plan, 28 Kasım 2026)

> **29 Kasım notu:** U1-tam yapıldı ve kazandı (yalnız T1: 0.653, B-devam 0.600; +0.053). Aynısı T2, FLAIR ve T1c
> için de yapıldı. U1-A/U1-B çapraz eğitimi **atlandı**: uzmanların çıktısı başka modele hazır girdi olmuyor, hibrit
> kodlayıcıları uçtan uca yeniden eğitiyor. Güncel plan ve sonuçlar: `asama3-plani.md`.

## Amaç
Elde yalnız T1 (t1n) varken segmentasyonu iyileştirmek. Bu, şu anki en zayıf durum.

| Model (doğrulama, 185 çekim, TTA-8) | WT | TC | ET | Ort |
|---|---|---|---|---|
| B (e77), yalnız T1 | 0.725 | 0.594 | 0.416 | **0.578** |
| B, 15 kombinasyon ortalaması | 0.845 | 0.761 | 0.649 | 0.752 |

**Fikir:** eksik sekansı tahmin etmek yerine, "T1'de tümör nasıl görünür" sorusunu ayrıca öğrenen bir model eğitmek. Her sekans ayrı ele alınır.

**Başarı ölçütü:** uzmanın yalnız-T1 ortalaması, aynı başlangıç ağırlığına sahip B'nin yalnız-T1 skorundan yüksek olmalı. Kıyas hasta düzeyinde eşleştirilmiş önyüklemeyle yapılır ve %95 güven aralığı 0'ı içermemeli.

## Literatür (2024 sonrası)
Ayrı sekans kodlayıcısı/uzmanı kullanmak ve tam sekanslı öğretmenden damıtmak 2024–2026'nın yüksek skorlu yöntemlerinin ortak öğeleri:
- **UniME** (arXiv 2604.22177, 2026): ortak kodlayıcıya ek olarak her sekansa ayrı CNN kodlayıcı kullanıyor. Yalnız-T1 sonuçları: BraTS 2023'te 83.1 / 73.4 / 55.4, BraTS 2024'te 82.8 / 68.8 / 66.0. 15 kombinasyon ortalaması BraTS 2023'te 90.4 / 84.5 / 75.6.
- **AdaMM** (MedIA 2026, arXiv 2509.15017): tam sekanslı öğretmen ile sekansa özel adaptör bankası. Yalnız-T1 sonucu BraTS 2024'te 75.7 / 45.4 / 42.8.
- **D3Seg** (arXiv 2605.22249): her sekansa bağımsız 3B kodlayıcı.
- **Çoklu uzman işbirliği** (Springer LNCS, 2025): eğitimde her sekansa ayrı kodlayıcı ve çözücü.
- **TASCCNet** (Diagnostics 2025), **Hölder ıraksaması** (arXiv 2507.01254) ve **Robust Divergence** (arXiv 2411.08305): tek sekanslı öğrenci ile damıtma.

Bizim yalnız-T1 ET skorumuz (0.416), AdaMM'in BraTS 2024 sonucuna (0.428) yakın. WT ve TC'de UniME ile arada büyük fark var.

## Tasarım

### 1. U1-tam: hızlı sınama (yönlendirme için)
- **Başlangıç:** B-devam'ın `en_iyi.pt`'si (e110). Girdi B ile aynı 8 kanal; yalnız T1 dolu, erişim maskesi `1000`. Böylece ağırlıklar doğrudan yüklenir ve değerlendirme kodu değişmeden çalışır.
- **Eğitim verisi:** 878 eğitim çekiminin hepsi. Her örnekte gizleme sabit: (t1c, t2w, t2f).
- **Ayarlar:** SGD Nesterov, lr 0.002 (poly), en fazla 30 epoch, sabır 10. Epoch başına ~5 dk, toplam ≤ 2,5 saat.
- **Doğrulama:** 185 çekim, yalnız-T1 görünümü. Model seçimi bu skora göre yapılır.
- **Kullanım:** yalnız yönlendirme. Elde tek T1 varsa U1-tam, diğer durumlarda B. Doğrulama ve test tahminlerinde kullanılır, Aşama 2'ye girdi olmaz. Bu yüzden B'den başlaması sızıntı yaratmaz.

### 2. U1-A / U1-B: çapraz katlamalı (Aşama 2'ye girdi olacaksa)
- **Yarılar:** Aşama 1'in F-A/F-B hasta yarılarıyla aynı. Paket manifestinde her eğitim çekiminin `kaynak` alanı hangi yarıda olduğunu gösteriyor. Aynı bölme, P3/P4 sızıntı testleri yeniden kullanılır.
- **Eğitim:** U1-A yalnız A yarısıyla, U1-B yalnız B yarısıyla eğitilir.
- **Tahmin:**
  - Eğitim çekimi: onu görmemiş yarının modeli tahmin eder (katman dışı tahmin).
  - Doğrulama ve test çekimi: iki modelin ortalaması.
- **Önemli: B'den başlanamaz.** B 878 çekimin hepsini gördü. U1-A B'den başlarsa B yarısını dolaylı olarak görmüş olur ve katman dışı tahminleri iyimser çıkar. Bu, B-mu'yu bozan "eğitimde fazla güvenme" sorununun aynısıdır. Bu yüzden sıfırdan eğitim yapılır (80 epoch, ~220 adım/epoch, ~2,5 dk/epoch, ~3,3 saat/model). U1-A yerelde, U1-B Kaggle'da paralel koşabilir.
- **Damıtma serbest:** tam sekanslı B'nin, yalnız o yarının görüntülerindeki tahminleri hedef olarak kullanılabilir. Diğer yarının etiket bilgisi taşınmaz.

### 3. İsteğe bağlı: damıtma
- **Ek kayıp:** λ · MSE(σ(öğrenci), σ(öğretmen)). Öğretmen, aynı hastaya 4 sekansın hepsini gören B; dondurulmuş ve TTA'sız.
- **Önce λ = 0** (yalın uzman) denenir, sonra λ = 0.5. Fark, ayrı bir koşuyla ölçülür.

## Kod (yeni dosya: `asama3_uzman.py`; Aşama 2 dosyaları değişmez)
Aşama 2 modülleri (`asama2_veri`, `asama2_model`) içe aktarılır. Değişen kısımlar:
1. `--acik t1n`: gizleme sabit, her çekimde diğer üç sekans gizli. Eğitim, doğrulama ve eğitim-ölçüm istekleri hep bu görünümde.
2. `--baslangic <en_iyi.pt>`: yalnız model ağırlıkları yüklenir; optimizasyon durumu sıfırdan başlar. Paket özeti ve kanal sayısı denetlenir.
3. `--yari A|B`: eğitim çekimleri manifestteki yarıya göre süzülür. Hasta kesişmesi ve doğrulama/test sızıntısı denetlenir.
4. `--damitma λ` (varsayılan 0): öğretmen B'nin 4 sekanslı tahmini, kayıp terimi olarak eklenir.
5. Asama2 eğitim döngüsünün geri kalanı (poly lr, AMP, derin gözetim, sürdürme, `epochlar.csv`, sabır) aynen korunur. `ust` kaydına acik, baslangic, yari ve damitma eklenir. Böylece sürdürme yanlış ayarla başlamaz.
6. **Değerlendirme betiği:** uzman bir "B" modeli gibi yüklenir. Yalnız `acik = 1000` görünümünde TTA-8 ile ölçülür. B ile eşleştirilmiş önyükleme yapılır. `--isci 0` kullanılır (fork kilitlenmesi).

## Sıra ve süre
| # | İş | Süre |
|---|---|---|
| 0 | B-devam (e110) yalnız-T1, TTA-8 skoru: kıyas noktası | ~5 dk |
| 1 | `asama3_uzman.py` yazımı, 2 çekimlik `--deneme` ile sınama | ~1 saat |
| 2 | U1-tam eğitimi (λ = 0) | ≤ 2,5 saat |
| 3 | Değerlendirme: U1-tam ve B-devam, yalnız T1, önyükleme | ~10 dk |
| 4 | Kazanç varsa: U1-A / U1-B çapraz eğitim (+ isteğe bağlı λ = 0.5) | ~3,5 saat (paralel) |
| 5 | Kazanç varsa: aynısı FLAIR, T2 ve T1c için | — |

Doğrulama, model seçimi için kullanıldığından biraz iyimserdir. Kilitli test (188 çekim) en sonda bir kez kullanılır; bunun için BraTS zip'i arkadaştan gelmeli.
