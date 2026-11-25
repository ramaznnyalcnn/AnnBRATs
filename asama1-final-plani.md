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

Elle seçim yerine, ayarlar pilotta rastgele aramayla seçilir (`hiperparametre_aramasi.py`). Her deneme 128 eğitim ve 32 doğrulama hastalık bir pilottur: en fazla 15 epoch, sabır 3, 28 koşul taraması kapalı. Tohum 2026 ile 11 ayar örneklenir. Deneme 0 elle seçilen ayardır (λ katsayısı 3, β 0,5, tümör 4, ET 4, lr 3e-4, wd 0,05, dropout 0,1, döndürme 10°, ölçek %10, yoğunluk alanı 0,1, yama düşürme %25).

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

## Koşular

| Koşu | İçerik | Yer | Tarih |
|---|---|---|---|
| P1 · Pilot, dinamik kayıp | Mevcut doğrusal yama katmanı + kopyasız çıkış + dinamik kayıp. 128 eğitim, 32 doğrulama hastası | Colab | 25 Kasım akşamı |
| P2 · Pilot, dinamik kayıp + CNN gövdesi | P1 + CNN gövdesi, aynı hastalar ve tohum | Colab, P1 ile paralel | 25 Kasım akşamı |
| Seçim | P1, P2 ve yerel MLP aynı doğrulama hastalarında. Kazanan seçim ölçütüyle belirlenir | Yerel | 26 Kasım |
| F-A, F-B · Çapraz tam eğitim | Kazanan yapılandırma, eğitim hastalarının iki yarısında ayrı ayrı (hasta düzeyinde, tohum 42, ET oranı dengeli) | Colab | 27–28 Kasım |
| F-T · Tam model (isteğe bağlı) | Bütün eğitim hastalarında. Raporun 28 koşul tablosu ve h_m deneyi için | Colab | Süre kalırsa 29 Kasım |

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

## Colab uyumu

- **Zip'siz önbellek modu (25 Kasım, hazır).** Defter 17 GB'lık zip'i yalnız arşiv üyelerinin adı, CRC'si ve boyutu için kullanıyordu. Zip varken bu bilgi `veri/onbellek/arsiv-manifesti.json`'a yazılır, zip yokken buradan okunur. Önbellek ve zip yolları `ASAMA1_ONBELLEK` ve `ASAMA1_KAYNAK` ortam değişkenleriyle değiştirilir. Zip'li ve zip'siz çalıştırma aynı çekim listesini (1251), bölmeyi, envanteri, veri imzasını ve hacimleri verdi. Colab'a önbellek klasörü (3,3 GB; 1063 eğitim ve doğrulama çekimi, uzman maskeleri dahil), envanter ve manifest gider. Test maskeleri önbellekte yoktur.
- CLI'dan Drive bağlanamadı (izin penceresi açılamıyor). Kalıcı depo bu bilgisayardır: veri her oturumun başında tek arşiv olarak yüklenir (~3,2 MB/s; tam önbellek ~17 dk, pilot alt kümesi ~5 dk), kayıtlar birkaç dakikada bir buraya indirilir.
- Kaynak koruması (`kaynak_kontrolu`) yerel sıcaklık sensörü veya `systemd` yoksa yalnız bellek denetimi yapar.
- Her koşu kesintiden kaldığı yerden sürer (`son.pt`, mevcut yapı). Checkpoint'ler Drive'a yazılır.
- Ücretsiz Colab genelde tek eşzamanlı GPU oturumuna izin verir. P1 ve P2'nin paralel koşması için ikinci oturumun açılabildiği önceden denetlenir. Açılamazsa P2 önce koşar.
