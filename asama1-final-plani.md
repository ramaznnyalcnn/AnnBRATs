# Aşama 1 · Final planı

**25 Kasım 2026 · Teslim 7 Aralık 2026**

Bu belge Aşama 1'in son biçimini, eğitim öncesi geçmesi gereken testleri, koşuları ve Aşama 2'ye teslim edilecek çıktıları sabitler. Gerekçeler ve ön ölçümler [tümöre duyarlı kayıp planında](asama1-tumor-kaybi-plani.md), genel proje [iki aşamalı planda](guncelleme-iki-asamali-yapi.md) yer alır.

## Semboller

Beyin hacmi 128 × 128 × 128 vokselli bir küptür. Bu küp 8 × 8 × 8 = 512 **yamaya** (her biri 16³ voksel), her yama da 4 × 4 × 4 = 64 **alt bölgeye** (her biri 4³ voksel) bölünür. Bütün beyinde 512 × 64 = 32 768 alt bölge, yani 32³'lük kaba bir ızgara vardır. Tahminler alt bölge düzeyindedir.

| Sembol | Anlamı | Boyut |
|---|---|---|
| m | Gizli sekansın adı (T1, T1c, T2 ya da FLAIR). Bir sembolün altındaki m "bu değer gizli sekans m içindir" demektir. | — |
| x | Açık sekansların görüntüsü. Her sekans kendi beyin alanında ortalaması 0, standart sapması 1 olacak biçimde normalize edilir (z puanı). | 128³, açık sekans başına |
| beyin maskesi | Bir sekansın sıfırdan farklı, yani beyin içi vokselleri. Girdi yalnız açık sekansların maskesini görür. | 128³ |
| y | Gizli sekansın bir alt bölgedeki gerçek ortalama değeri. Hedef budur, yalnız kayıpta ve ölçümde kullanılır. | 32³ |
| geçerli alt bölge | Hacminin en az yarısı beyin içinde olan alt bölge. Kayıp ve ölçüm yalnız bunlarda yapılır. | 32³ |
| token | Bir yamanın 256 sayılık özeti. Ağ her açık sekansın her yaması için bir token üretir. | 256 |
| h_m | Gizli sekans m için her yamada ağın iç temsili: "bu küpte m nasıl görünürdü" bilgisini taşıyan 256 sayı. Çıkış katmanı μ ve s'yi yalnız buradan okur. | 8 × 8 × 8 × 256 |
| μ (mu) | Gizli sekansın her alt bölgedeki tahmini ortalaması. Gerçek değer y ile karşılaştırılır. | 32³ |
| s | Tahmin varyansının logaritması. Ağ belirsizliği bu biçimde üretir. | 32³ |
| σ (sigma) | Tahminin standart sapması, σ = e^(s/2). Büyük σ "bu alt bölgeden emin değilim" demektir. | 32³ |
| U_m | Bir yamadaki geçerli alt bölgelerin ortalama varyansının karekökü. σ'nın yama düzeyindeki özetidir. | 8 × 8 × 8 |
| yama geçerliliği | Yamada en az bir geçerli alt bölge olup olmadığı. | 8 × 8 × 8 |
| ET, NCR, ED | Uzman maskesindeki tümör parçaları: kontrast tutan tümör (etiket 3), nekroz (1), ödem (2). | 128³ |
| pay_ET, pay_tümör | Bir alt bölgenin ET'ye ya da tümörün tamamına düşen payı (0 ile 1 arası). | 32³ |
| p_tümör | Konum atlası: eğitim hastalarında o alt bölgede tümör görülme sıklığı. Her hastada aynıdır. | 32³ |
| w | Dinamik kayıpta bir alt bölgenin ağırlığı. | 32³ |
| NLL | Negatif log olabilirlik: ½ · ((μ − y)² / σ² + log σ²). Hem hatayı hem belirsizliğin dürüstlüğünü ödüllendirir. | — |
| MAE | Ortalama mutlak hata, ortalama \|μ − y\|. | — |
| kapsama90 | Gerçek değerin μ ± 1,645 σ aralığına düşme oranı. İyi kalibre bir modelde %90'a yakındır. | — |

Eski `karisim` sürümünde μ iki parçaydı: r, h'den okunan kısım; c, açık sekanslardan doğrudan alınan kopya. Final sürümde c yoktur, μ tamamen h'den gelir.

## Son biçim

**Girdi.** Açık sekansların normalize hacimleri ve kendi beyin maskeleri. Gizli sekans, uzman maskesi ve gizli sekansın beyin maskesi ağa hiçbir zaman verilmez.

**Ağ.**

1. **CNN gövdesi.** Her açık sekansa aynı ağırlıklı küçük bir 3B CNN uygulanır: dört adımlı konvolüsyon bloğu (128³ → 64³ → 32³ → 16³ → 8³, kanallar 16, 32, 64, 128), ardından 1³ konvolüsyonla 256 kanala izdüşüm. Çıktı yama başına bir tokendir. Eski tek doğrusal `Conv3d(1, 256, 16, stride=16)` katmanının yerini alır.
2. **Konum ve sekans gömmesi.** Tokenlara yamanın konumu ve sekansın kimliği eklenir (mevcut yapı).
3. **Kaynak kodlayıcı.** Açık sekansların tokenları iki Transformer katmanında birbirini görür (mevcut yapı, `KAYNAK_BLOK = 2`).
4. **Hedef sorgu.** Her gizli sekans m için her yamada bir sorgu tokenı vardır. İki çapraz dikkat bloğu bu sorguyu açık tokenlarla günceller (mevcut yapı, `BLOK = 2`). Sonuç h_m'dir.
5. **Çıkış.** Tek doğrusal katman h_m'den her alt bölge için μ ve s üretir. Kopya yolu (`KARISIM`) yoktur.

**Kayıp.**

```text
L      = L_NLL + λ(epoch) · L_w
L_NLL  = geçerli alt bölgelerde ortalama ½ · ((μ − y)² / σ² + s)        # ağırlıksız, σ'yı öğretir
L_w    = Σ w · |μ − y| / Σ w                                            # dinamik ağırlıklı hata, yalnız μ'ye
w      = (p_tümör / ortalama p_tümör + 1 + 4 · pay_tümör + 4 · pay_ET) / 2
λ      = 0 (epoch 1), 0,5 (epoch 2), 1 (epoch 3 ve sonrası)
```

p_tümör yalnız eğitim maskelerinden hesaplanır. L_w'de σ yoktur, böylece ağırlık belirsizlik kalibrasyonunu bozmaz. λ'nın ısınması modelin önce bütün beyni öğrenmesini sağlar.

**Eğitim ayarı.** `karisim-duzenli`'nin düzenlileştirmesi korunur: ayna ve yoğunluk artırması, açık yamaların %15'ini düşürme, dropout 0,1, ağırlık çürümesi 0,05. Mimari değiştiği için ağ sıfırdan başlar. Bu nedenle öğrenme oranı ince ayardaki 1e-4 → 1e-5 yerine 200 adımlık ısınmadan sonra kosinüsle 3e-4 → 3e-5'tir. Üst sınır 40 epoch, sabır 5 epoch. Pilotta bir epoch 640 adımdır (tam eğitimde 4390), bu yüzden 20 epoch yakınsamaya yetmeyebilir. P1 önce 20 epoch'la başlatıldı, 3. epoch'ta durdurulup 40 epoch'la yeniden başlatıldı (25 Kasım 11:03).

**Model seçimi.** Ölçüt önceden sabittir: doğrulama hastalarında beş eğitim görünümü üzerinden **(bütün beyin MAE'si + ET MAE'si) / 2**. Ağırlıksız NLL ayrıca kaydedilir ama seçimde kullanılmaz. `dikkatsiz` koşusunda düşük NLL'nin MAE'ye yansımadığı görüldü.

## Eğitim öncesi testler

Hepsi geçmeden koşu başlamaz. Testler defterde ayrı bir hücrede çalışır ve başarısızlıkta hata verir.

| Test | Ne denetler | Geçme koşulu |
|---|---|---|
| T1 · Veri kopyası | Envanterdeki voksel içerik özetleri | Beş hacmin hiçbirinde iki çekim aynı özeti paylaşmaz |
| T2 · Hasta ayrımı | Bölme tablosu | Hiçbir hasta birden fazla bölmede değildir |
| T3 · Değişmezlik | Gizli sekans ve uzman maskesi gürültüyle değiştirilerek ağ yeniden çalıştırılır | μ, s ve h_m bit düzeyinde aynıdır |
| T4 · Test kilidi | `hacim(c, "seg")` bir test çekimiyle çağrılır | Son değerlendirme bayrağı kapalıyken hata verir |
| T5 · Atlas kaynağı | p_tümör'ü kuran çekim listesi | Yalnız eğitim çekimleri |
| T6 · Kopya yolu | Ağ yapılandırması | `KARISIM` kapalı, çıkış katmanı yalnız h_m'yi görür |
| T7 · Eksen sırası | Konum kodlayan yapay hacim | Yama ve alt bölge sırası, h_m'nin 8³ açılımı ve geri dönüşüm anatomik olarak doğrudur (25 Kasım'da geçti) |
| T8 · Duman | 4 eğitim çekimi, 50 adım | Kayıp düşer, NaN yoktur, ağırlık payı tümörde yaklaşık %20'dir |

## P1 bulgusu ve düzeltme (25 Kasım öğlen)

P1 pilotunda seçim ölçütü 3. epoch'ta en iyi değerine ulaştı. Sonraki epoch'larda bütün beyin MAE'si düşerken ET MAE'si yükseldi. 20 eğitim ve 20 doğrulama hastasında yapılan ölçümde ET MAE'si **eğitim hastalarında da** yükseldi (3. epoch 1,022 → 7. epoch 1,055). Doğrulamada aynı değerler 0,952 ve 0,992'dir. Sorun ezberleme değildir: Gauss NLL'de model zor bölgelerde σ'yı büyüterek hatanın cezasını küçültür ve tümörü ihmal eder. Normal dokuda σ küçüldükçe NLL'nin oraya çektiği kuvvet dinamik terimi bastırır.

Düzeltme:

- **β-NLL** (Seitzer ve ark., 2022): eğitim kaybı NLL · σ^(2β). σ^(2β) gradyansızdır, doğrulama NLL'si saf kalır.
- **Dinamik terim katsayısı** (`dinamik.katsayi`): λ = katsayı × ısınma.
- **Uzaysal artırma** (`artirma_v2`): ayna, küçük döndürme ve ölçek, yavaş yoğunluk alanı, daha çok yama düşürme. Dönüşüm uzman maskesine de uygulanır, dinamik ağırlık dönüşümden sonra hesaplanır. Sınamada maske dışında tümör ya da sinyal kalmadı, T1–T1c ilişkisi korundu. Döndürme interpolasyonu ince ET halkasını voksel düzeyinde soldurur, kutu düzeyinde ET hedefindeki kayma en fazla 0,08'dir.

## Rastgele hiperparametre araması

Elle seçim yerine, ayarlar pilotta rastgele aramayla seçilir (`hiperparametre_aramasi.py`). Her deneme 128 eğitim ve 32 doğrulama hastalık bir pilottur: en fazla 15 epoch, sabır 5, erken durma en az 8 epoch'tan önce devreye girmez, 28 koşul taraması kapalı. Aynı anda üç deneme koşar. İlk sürüm sabır 3 ile başlatılmış, P1'de gürültülü ET ölçüsünün yarım eğitilmiş 3. epoch'u seçtiği görülünce (185 doğrulama çekiminde beyinde basit referansı geçen koşul 0/28) 25 dakika sonra durdurulup bu protokolle yeniden başlatıldı (25 Kasım 12:37). Pilotta bulunan düzenlileştirme ayarları (dropout, ağırlık çürümesi, artırma) küçük veride daha güçlü değerleri kayırır; tam eğitime taşınırken bir kademe yumuşatılır. Tohum 2026 ile 11 ayar örneklenir. Deneme 0 elle seçilen ayardır (λ katsayısı 3, β 0,5, tümör 4, ET 4, lr 3e-4, wd 0,05, dropout 0,1, döndürme 10°, ölçek %10, yoğunluk alanı 0,1, yama düşürme %25).

| Özellik | Aralık | Ölçek |
|---|---|---|
| λ katsayısı | 0,5–10 | log |
| β | 0–1 | doğrusal |
| tümör ağırlığı | 1–8 | doğrusal |
| ET ağırlığı | 0–8 | doğrusal |
| öğrenme oranı | 1e-4–1e-3 (son değer onda biri) | log |
| ağırlık çürümesi | 0,01–0,1 | log |
| dropout | 0–0,2 | doğrusal |
| döndürme | 0–15° | doğrusal |
| ölçek | 0–%15 | doğrusal |
| yoğunluk alanı genliği | 0–0,2 | doğrusal |
| yama düşürme | %10–35 | doğrusal |

Seçim ölçütü değişmez: doğrulamada (bütün beyin MAE + ET MAE) / 2, her denemenin en iyi epoch'unda. 32 doğrulama hastası gürültülü olduğundan en iyi iki ya da üç aday 185 doğrulama çekiminin tamamında 28 koşul taraması ve kopya testiyle teyit edilir. Test bölmesi kullanılmaz. Kazanan ayar tam eğitime (ve çapraz F-A, F-B eğitimlerine) geçer. Sonuçlar `sonuclar/asama1-v4/pilot/arama-sonuclari.csv` dosyasındadır.

**Ara sonuç (25 Kasım 23:00, 9/12 deneme bitti).** En iyi üç: arama-03 0,709, arama-08 0,717, arama-05 0,718. Bitmeyen üç deneme (02, 10, 11) aynı epoch'larda arama-03'ün gerisinde. Skorlar dar bir aralıkta (0,709–0,728); arama-03'ün son beş epoch'u kendi içinde ±0,004 oynar, bu yüzden ilk üçün sırası 32 hastayla kesin değildir. Dokuz denemede yalnız tümör ağırlığının sıra korelasyonu anlamlı düzeydedir (−0,80; diğerleri |ρ| ≤ 0,53). Kazanan 7,86 ile aralığın üst sınırındadır.

**Ek denemeler (önceden sabit).** Aralığın dışını görmek için arama-03'ün ayarı korunur, yalnız tümör ağırlığı 10, 12 ve 16 alınır (`ek-t10`, `ek-t12`, `ek-t16`). Bunlar da aynı ölçütle sıralamaya girer. Üç paralel deneme bu makinede (14 GB RAM, RTX 3050 Ti 4 GB) arama-02'yi OOM ile düşürdüğü için ek denemelerde aynı anda en fazla iki deneme koşar; düşen deneme kendi kaydından en fazla üç kez sürdürülür.

**Gece zinciri (`gece_zinciri.py`, 25 Kasım 23:07; 26 Kasım 01:29'da güncellendi).** İlke: gereğinden fazla koşu yapılmaz, tam eğitimin süresi korunur.

- *Koşullu ek denemeler.* 10, 12, 16 sırayla denenir; sıradaki yalnız öncekinin o ana kadarki en iyi pilot skorunu geçmesi durumunda koşar. ek-t10 00:33'te başladı.
- *Mimari kararı tam eğitimden önce (önceden sabit kural).* Kaggle'daki `p2-govde` ve `p1-tohum7` kullanılır; tohum gürültüsü = |arama-03 − p1-tohum7|. P2 yalnız arama-03'ü bu gürültüden büyük farkla ve bütün P1 pilotlarının en iyisini geçerse seçilir; o zaman tam eğitim arama-03 ayarı + gövdeyle koşar. Aksi halde (Kaggle sonucu yoksa da) en iyi P1 pilotunun ayarıyla. Böylece F-T bir kez eğitilir; önceki planda P2 kazanırsa F-T ikinci kez eğitilecekti (~20 saat). Kural sahte sonuçlarla sınandı.
- *Tam eğitim.* Bütün eğitim hastaları, en fazla 40 epoch, sabır 5, en az 8 epoch; ağırlık çürümesi yarıya iner (pilotta güçlü düzenlileştirme kayırıldığı için bir kademe yumuşatma).

**Gövdeli sürüm sonucu (Kaggle, 26 Kasım 02:00).** Aynı 128/32 hastada, arama-03 ayarıyla: gövdeli sürüm 0,7138 (13. epoch; beyin MAE 0,469, ET MAE 0,958), P1 tohum tekrarı 0,7098 (7. epoch; 0,480, 0,940), arama-03 0,7093 (13. epoch; 0,464, 0,954). Tohum gürültüsü 0,0006; arama-03'ün sonucu başka tohumla da tekrarlandı. Gövdeli sürüm P1'i geçemedi, kural gereği tam eğitim P1 ile koşar; gövdeli sürüm raporda mimari karşılaştırma satırı olarak kalır. Kaggle GPU kullanımı 2,3 / 30 saat.

**F-A/F-B ilk oturumu (Kaggle, 26 Kasım 08:51–20:05).**
- Tam eğitim ayarı ek-t12'dir: tümör ağırlığı 12, kullanıcı kararıyla ek-t16 koşulmadı.
- F-A süre sınırına 26. epoch'ta takıldı ve hâlâ iyileşiyordu: en iyi 24. epoch, seçim 0,6549.
- F-B 11. epoch'ta erken durdu: en iyi 6. epoch, 0,7306.
- İki yarı da 4–12. epoch'larda düzlükte kaldı. F-A bu düzlükten 13. epoch'tan sonra öğrenme oranı düştükçe çıktı; F-B'de sabır 5 bu düzlükte doldu.
- Yarılar aynı kalitede olsun diye ikisi de erken durmasız 40 epoch'a (sabır 40) tamamlanır ve en iyi doğrulama epoch'u seçilir.
- Sabır ve en az epoch yalnızca durma anını belirler, o ana kadarki eğitimi değiştirmez. Bu yüzden sürdürme karşılaştırması artık bu iki ayarı yok sayar; gerçek kayıtlarla sınandı.
- Devam oturumu `brats-asama1-capraz-2` (kernel_sources ile önceki çıktı), 26 Kasım 20:20.
- Tahmini bitiş: F-A ~02:30. F-B ~07:45'te süre sınırına gelir ve ~37. epoch'ta olur; kalan epoch'lar için kısa bir üçüncü oturum gerekir.
- F-T yerelde sabır 5 ile sürüyor; düzlükte erken durursa aynı yolla sürdürülür.

Mimari kararı zincire girdiği için geliştirme defteri 01:29'da ana deftere taşındı. Bütün yeni özellikler varsayılan olarak kapalıdır ve kapalıyken ağ eski sürümle bit düzeyinde aynıdır.

## Koşular

Hız ölçümleri: yerelde (RTX 3050 Ti) tam eğitim adımı 0,575 sn, epoch yaklaşık 38 dakika; Kaggle T4'te adım 0,61 sn, pilot epoch'u 7 dakika (25 Kasım, iki GPU aynı tohumla aynı sonucu verdi). Kaggle GPU kotası haftada 30 saattir, 28 Kasım 03:00'te yenilenir.

| Koşu | İçerik | Yer | Durum / tarih |
|---|---|---|---|
| Rastgele arama + ek denemeler | 12 + koşullu en fazla 3 pilot, P1 mimarisi, 128 eğitim / 32 doğrulama hastası | Yerel | 26 Kasım ~04:30–08:30 biter |
| F-T · Tam model | Kazanan ayar (P1), bütün eğitim hastaları, sonunda 185 çekimde 28 koşul taraması. Raporun 28 koşul tablosu ve h_m deneyi için; Aşama 2 paketini beklemez | Yerel | Zincir başlatır (~04:30–08:30), ~15–20 saat |
| P2 · Pilot, CNN gövdesi | arama-03 ayarı + CNN gövdesi, aynı hastalar ve tohum (`p2-govde`) | Kaggle GPU 0 | 25 Kasım 23:50 başladı, ~2 saat |
| P1 tohum tekrarı | arama-03 ayarı, yalnız tohum 7 (`p1-tohum7`). P1–P2 farkı ancak tohum gürültüsünden büyükse anlamlı sayılır | Kaggle GPU 1 | P2 ile aynı oturumda |
| Yerel MLP referansı | 16 yerel öznitelikli küçük MLP (alt bölge, 3³ ve 5³ komşuluk ortalamaları, yerel std, konum), 28 koşulun her biri için ayrı, 150 eğitim çekiminde eğitilir, 185 doğrulama çekiminde ölçülür. Kabul ölçütü 1'in referansı. Ön ölçüm yalnız dört koşuldaydı | Kaggle CPU (GPU kotası harcamaz) | 26 Kasım |
| 185 teyidi | Ertelendi: gövdeli sürüm elendi ve tohum tekrarı arama-03'ü doğruladı (0,7098 / 0,7093). Kaggle GPU'ları F-A/F-B'de; gerekirse 28 Kasım'da en iyi iki P1 adayıyla | Kaggle | — |
| Seçim | Gövdeli sürüm ile P1, gece zincirinin önceden sabit kuralıyla (26 Kasım 02:00: P1) | — | Tamam |
| F-A, F-B · Çapraz tam eğitim | F-T ile aynı ayar, eğitim hastalarının iki yarısında ayrı ayrı (hasta düzeyinde, tohum 42, ET oranı dengeli), aynı anda iki T4'te; eğitim sonrası 28 koşul taraması kapalı. Aşama 2'nin çıktı paketi bunlardan üretilir. Duman testi 26 Kasım 02:10'da geçti | Kaggle | Zincir başlatır (~04:30–08:30), ~11 saat; ~16:00–19:30 biter |
| (kaldırıldı) F-T(P2) | Mimari kararı artık F-T başlamadan veriliyor; F-T bir kez eğitilir | — | — |

**Koşulardan önce yazılacak kod (26 Kasım sabahı).** Her biri T8 duman testinden ve eski koşularla bit düzeyinde aynılık denetiminden geçer.

1. **CNN gövdesi (25 Kasım gece, tamam).** `govde: true` ile açılır (Son biçim, madde 1). Gövdenin ikinci girdi kanalı sekansın kendi beyin maskesidir, görüntü maskeyle çarpılarak girer. CPU sınamaları: kapalıyken ağırlıklar ve μ, s, h eski sürümle bit düzeyinde aynı; açıkken bütün gradyanlar sonlu; maske dışına ve düşürülen yamaya konan gürültü çıktıyı değiştirmiyor; kayıttan yeniden kurulan ağ aynı çıktıyı veriyor. Parametre sayısı 3,32 M'den 2,60 M'ye iner (gövde 0,32 M, eski yama katmanı 1,05 M). `GOVDE` kayda yalnız açıkken yazılır, eski kayıtlar ve sürdürme değişmez. Ayrıca `tohum` anahtarı eklendi (verilmezse 42).
2. **Değerlendirme modu (25 Kasım gece, tamam; canlı sınama 185 teyidinde).** Biten bir pilot kendi ayarıyla ve `tum_dogrulama: true` ile yeniden çalıştırılır. Sürdürme karşılaştırması `tum_dogrulama`'yı yok sayar (eğitimi değiştirmez), eğitim adımı kalmadığından koşu doğrudan 185 doğrulama çekiminde 28 koşul taramasına geçer; kopya testi aynı süreçte `ASAMA1_KOPYA_TESTI` ile çalışır. Sınama arama-03'ün gerçek kaydıyla: `tum_dogrulama` farkı kabul edildi; lr, `GOVDE` ve hasta listesi farkı reddedildi. Hazırlık betiği `degerlendirme_hazirla.py` (Kaggle kopyasında) pilot kayıtlarını ve ayarları kod veri setine koyar.
3. **Yarım bölme (25 Kasım gece, tamam).** `yari: "A"/"B"` yalnız kendi dizini `capraz-A`/`capraz-B` ile kullanılır; aynı makinede aynı anda koşan iki yarı ortak tabloları birbirinin üzerine yazmaz. ET'li ve ET'siz eğitim hastaları ayrı ayrı tohum 42 ile karıştırılıp sırayla A ve B'ye verilir; `yari-bolmesi.csv` yazılır, iki yarıda ortak hasta varsa koşu durur (T2). Ortak geometri bütün eğitim hastalarından gelir (önbellek aynı kalır); atlas ve eğitim referansları yalnız yarının çekimlerinden kurulur. Gerçek bölmeyle sınama: A 397 hasta / 440 çekim, B 396 / 438, ikisinde de 386 ET'li hasta; yarılar ayrık ve bütün eğitim hastalarını kapsıyor.
4. **Kaggle'da oturumlar arası sürdürme (25 Kasım gece, tamam).** F-A ve F-B yarım veride epoch başına ~25 dakika sürer; 25 epoch ~10,5 saattir, 12 saatlik oturum sınırına yakındır. Kosucu koşuları `sure_saat` (varsayılan 11,25) dolunca kendisi durdurur, oturum düzgün biter (defter her 100 adımda ara kayıt yazar, kayıp en fazla ~1 dakika). Sonraki oturumun çekirdeği öncekinin çıktısını `kernel_sources` ile alır, kosucu önceki sonuçları çalışma alanına kopyalar ve koşu `son.pt`'den sürer. Kosucu ayrıca GPU başına kuyruk ve görev başına ortam değişkeni destekler. Yerel benzetimle sınandı: kuyruk dağılımı, ortam aktarımı, önceki oturumdan sürdürme ve süre sınırında durdurma doğru çalıştı.
5. **Tümör sondası.** h_m'den gradyansız doğrusal sondayla ET, NCR ve ED payı; eğitim hastalarında öğrenilir, doğrulamada ölçülür. CPU'da çalışabilir.
6. **Çıktı paketi.** "Aşama 2'ye teslim" bölümündeki biçimde ve çapraz üretimle μ, σ, U_m dosyaları.
7. **Yerel MLP betiği.** Ön ölçümdeki tek seferlik betik (`agirlik_tavani_nll.py`, depoda değildi) 28 koşula genişletilip depoya alınır.

Geliştirme, gece koşularını bozmamak için Kaggle kod kopyasında (`~/kaggle-yukleme/kod`) yapılır. Ana deftere F-T(P1) başladıktan sonra taşınır; o ana kadar başlayan koşular değişmemiş defteri okur.

## Takvim

| Gün | Yerel | Kaggle | Kod |
|---|---|---|---|
| 25 Kasım gece | Arama + ek denemeler | Hız testi (tamam) | — |
| 26 Kasım | Ek denemeler biter; F-T başlar | F-A + F-B (gündüz, ~11 saat) | Çıktı paketi kodu (madde 6); akşam paket üretilir, Aşama 2 başlar |
| 27 Kasım | F-T biter, 28 koşul tablosu | Aşama 2 | Koşu sonrası ölçümler (kopya testi, aşırı uyum, kalibrasyon, F-A − F-B farkı); yerel MLP (madde 7) |
| 28 Kasım | Tümör sondası; kabul ölçütleri tablosu | Kota yenilenir (30 saat); Aşama 2 | — |
| 29 Kasım | Tampon; A kısmı raporu taslağı | — | — |

## Koşu sonrası ölçümler

1. 28 koşul tablosu: bütün beyin, ET, ödem ve normal doku MAE'si; NLL; kapsama90; en iyi basit referansı geçen koşul sayısı.
2. **Kopya testi** (defter hücresi `kopya-testi-kod`), her koşulda ET'de:
   - eğim farkı = β(μ | açık sekans) − β(y | açık sekans), her açık sekans için. Kopyayı ölçer;
   - sapma = ortalama(μ − y), hasta ağırlıklı. Tümör parlaklığındaki sistematik hatayı (kopya ya da büzülme) ölçer.
   Kabul: her açık sekans için eğim farkı ≤ 0,30 ve |sapma| ≤ 0,25. İlk taslaktaki eğim oranı, gerçek eğim sıfıra yakın olduğunda kararsız kaldığı için farkla değiştirildi (P1 sonuçları görülmeden önce, 25 Kasım). 15 doğrulama çekiminde referanslar:

   | Model | Kopyasız koşul | İki ölçütü geçen |
   |---|---|---|
   | karisim-duzenli | 7/28 | 1/28 |
   | dikkatsiz | 28/28 | 7/28 |

   `dikkatsiz` kopyalamaz ama tümör parlaklığını düşük tahmin eder (FLAIR hedefinde ET sapması yaklaşık −1,4). Yerel MLP sonuçları ayrıca raporlanır.
3. **Tümör sondası:** gradyan geçirmeden h_m'den doğrusal sondayla ET, NCR ve ED payı. `karisim-duzenli`'nin h_m'siyle karşılaştırılır.
4. Aşırı uyum testi (eğitim ve doğrulama farkı) ve σ kalibrasyonu.
5. Yarım veriyle eğitilen F-A ve F-B'nin aynı doğrulama hastalarındaki farkı.

## Kabul ölçütleri

- Bütün beyin MAE'sinde yerel MLP referansını her koşulda geçmek.
- T1 + T2 + FLAIR → T1c'de ET MAE'sini 1,40'ın altına indirmek.
- Kopya testinden her koşulda geçmek.
- Bütün beyin MAE'si `karisim-duzenli`'ye göre en fazla 0,01 kötüleşebilir.
- Kapsama90 bütün beyinde %88–92 aralığında kalır.

Ölçütlerden biri tutmazsa sonuç olduğu gibi raporlanır. Ölçütler sonradan değiştirilmez.

## Aşama 2'ye teslim

Aşama 1 çıktısı Aşama 2'ye **isteğe bağlı** bir girdi olarak verilir. Aynı segmentasyon kodu bir bayrakla Aşama 1 çıktısını alır ya da almaz.

Her çekim ve her test görünümü için bir `.pt` dosyası (mevcut `tahmini_kaydet` biçimi):

- her gizli sekans m için μ_m ve σ_m (32³), U_m ve yama geçerliliği (8³);
- sekans sırası, mevcutluk ve görünürlük bayrakları, checkpoint özeti (sha256, epoch).

**Çapraz üretim.** Aşama 2'nin eğitim hastalarında girdi, o hastayı görmemiş modelden gelir (A yarısı için F-B, B yarısı için F-A). Doğrulama ve test hastalarında μ iki modelin ortalaması, σ iki Gauss karışımının standart sapmasıdır. h_m iki modelde farklı gizil uzaylarda olduğundan çapraz üretimde verilmez. h_m yalnız F-T'den ek deney olarak ve kayma uyarısıyla kullanılabilir.

## Kaggle uyumu

Colab yerine Kaggle kullanılır: iki T4 aynı anda, haftada 30 GPU saati ve CLI ile tam otomasyon.

- **Zip'siz önbellek modu (25 Kasım, hazır).** Defter 17 GB'lık zip'i yalnız arşiv üyelerinin adı, CRC'si ve boyutu için kullanıyordu. Zip varken bu bilgi `veri/onbellek/arsiv-manifesti.json`'a yazılır, zip yokken buradan okunur. Önbellek ve zip yolları `ASAMA1_ONBELLEK` ve `ASAMA1_KAYNAK` ortam değişkenleriyle değiştirilir. Zip'li ve zip'siz çalıştırma aynı çekim listesini (1251), bölmeyi, envanteri, veri imzasını ve hacimleri verdi. Test maskeleri önbellekte yoktur.
- **Veri setleri (gizli).** `brats-asama1-onbellek`: önbellek tek dosya `onbellek.paket` (düz tar, 3,5 GB; 1063 eğitim ve doğrulama çekimi, uzman maskeleri dahil). Uzantı bilerek `.tar` değildir: Kaggle `.tar`'ı ve içindeki `.pt.gz` dosyalarını açıp defterin okuyamadığı klasörlere çeviriyordu. `brats-asama1-kod`: defter, `gpu_pilotu.py`, `gorev.json`, `ayar/` ve pilot referansları; klasörler `--dir-mode zip` ile yüklenir.
- **Çekirdek.** `kaggle_kosucu.py`, `gorev.json`'daki her ayarı ayrı bir T4'te aynı anda koşturur; GPU yoksa açık hatayla durur. Sıcaklık beklemesi kapalıdır (`ASAMA1_SOGUMA=0`). GPU ve internet için hesapta telefon doğrulaması gerekir (25 Kasım'da yapıldı); doğrulama olmadan çekirdek sessizce CPU imajında başlıyordu.
- **Sürüm farkı.** Kaggle'daki yeni nibabel, liste biçimli afin matrisini kabul etmiyordu; defterde `np.asarray` ile düzeltildi. Geometri kimliği değişmedi.
- Her koşu kesintiden kaldığı yerden sürer (`son.pt`). Oturumlar arası sürdürme, kod listesindeki madde 4'tür.
