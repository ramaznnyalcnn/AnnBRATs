# A kısmı · Eksik MR sekansının koşullu tahmini

Elimizde T1, T2 ve FLAIR varken aynı hastanın kontrastlı T1 (T1c) sekansındaki hangi bölgesel sinyalleri tahmin edebiliriz? A kısmında bu soruyu, T1c’yi modelden gizleyip tahmini gerçek ölçümle karşılaştırarak yanıtlayacağız. Aynı yöntem T1, T2 ve FLAIR hedefleri için de uygulanır. Teslimler hasta ve çekim envanteri, sabit bölme ve görünüm listeleri, gizli hedef başına tahmin matrisi ve hasta bazında hata ve kalibrasyon raporudur. Segmentasyona aktarım sonraki aşamadır. [İki aşamalı proje planı](guncelleme-iki-asamali-yapi.md)

## Çekimlerin seçimi ve hasta bölmesi

İlk deney BraTS 2023 Adult Glioma etiketli eğitim paketiyle yapılır. Her çekim için kaynak, hasta veya doğrulanmış hasta grup kimliği, çekim kimliği, T1, T1c, T2, FLAIR ve uzman maskesi envantere yazılır. Dosyaların okunabildiği, sonlu değerler içerdiği, her MR’da beyin sinyali bulunduğu, hacimlerin ve maskenin şekil, yönelim ve fiziksel ızgaralarının eşleştiği kontrol edilir. Maske için beklenen etiketler 0, 1, 2 ve 3’tür. Kontrast tutan tümör bölgesinin (ET) etiketi 3’tür. ET içermeyen geçerli çekimler korunur. [Eğitim paketi](https://www.synapse.org/Synapse:syn51514132) · [Sürüm ve etiket bilgisi](https://www.synapse.org/Synapse:syn51156910/discussion/threadId=10714)

Kontrollü gizleme için dört gerçek sekansı bulunan çekimler kullanılır. Eksik veya bozuk dosya, uyumsuz ızgara ve şüpheli kopya envantere gerekçesiyle işlenir. Yeniden paketlenmiş birebir kopyalar açılmış voksel içeriği ve uzamsal bilgi üzerinden bulunur. Çelişen maskeler ve hasta kimlikleri incelenir. Aynı hastanın farklı zamanda yapılan geçerli çekimleri tek hasta altında korunur. Başka bir koleksiyon ancak hasta ve çekim eşleşmesi çözüldüğünde eklenebilir. Aynı vakayı farklı paketlerden toplamak örnek sayısını artırmaz.

Ayıklama tamamlandığında **benzersiz hastaların %70’i eğitime, %15’i doğrulamaya, %15’i teste** ayrılır. Sabit tohum 42 ile oluşturulan liste iki aşamada da kullanılır. Mümkünse her bölmede ET içeren hasta oranı yakın tutulur. Aynı hastanın tüm çekimleri, yamaları ve gizleme görünümleri aynı bölmededir. Her kümenin gerçek hasta ve çekim sayısı, elde edilen oranlar ve dışlama sayıları raporlanır. Sonradan eklenen etiketsiz veri de bölmelerle hasta ve kopya açısından denetlenir. Aşama 1’in özdenetimli eğitimi yalnız eğitim hastalarını kullanır.

## Eğitim görünümleri ve gizleme

Bir görünüm, bir çekimi belirli sekanslarla modele sunar. Her görünümde hangi sekansların diskte gerçekten bulunduğu ve hangilerinin bu geçişte modele açık olduğu iki ayrı dört elemanlı maske ile kaydedilir. Yapay olarak gizlenen gerçek sekans, karşılaştırma hedefidir. Doğal olarak eksik bir sekans için çıkarımda tahmin üretilebilir. Bu durumda gerçek değerle kayıp veya hata hesabı yapılamaz.

| Tümüyle gizlenen sekans sayısı | Çekim başına görünüm | Tüm eğitim görünümlerindeki pay | Aşama 1’in hedefli görünümlerindeki pay |
|---|---:|---:|---:|
| 0 | 1 | 1/6 | — |
| 1 | 3 | 3/6 | %60 |
| 2 | 1 | 1/6 | %20 |
| 3 | 1 | 1/6 | %20 |

Her çekimde bir kez yalnız T1c gizlenir. Tek eksikli diğer iki görünüm için T1, T2 ve FLAIR arasından iki farklı sekans seçilir. Altı olası eksik çift, dört olası eksik üçlü ve tek eksikli diğer görünümler eğitim çekimleri arasında dengeli dağıtılır. Seçimler tohum ve epoch numarasından yeniden üretilebilir. Her epoch yeni çift ve üçlüler örneklenir, çekim–maske çiftlerinin sırası birlikte karıştırılır. Böylece her çekimin beş hedefli görünümünde en az bir sekans açık kalır. Altıncı, tam görünüm segmentasyon ve tam veri karşılaştırması için saklanır. Aşama 1’in ilk deneyinde açık sekansların bütün yamaları korunur. Yama gizleme, etkisi ayrıca sınanabilecek bir ek deneydir.

Örneğin bir çekimin altı görünümünde gizlenenler sırasıyla hiçbiri, T1c, T1, FLAIR, T1+T2 ve T1c+T2+FLAIR olabilir. 100 eğitim çekimi böylece 600 görünüm verir. Bunların 500’ünde Aşama 1 için ölçülebilir bir gizli hedef vardır. Bu 500 görünüm yine aynı 100 çekime aittir.

## Ağın girdisi ve tahmin hedefi

1. Hizalanmış kaynak hacimlerden ortak 128³ ızgara üretilir. Aynı hasta bölmesindeki bütün eğitim ziyaretlerinin T1 çekimlerindeki beyin kutularının birleşimi, her yönde 12 voksel pay ve sıfır dolgu ile ortak kübik görüş alanını belirler. Küp 128³ boyutuna her eksende eşit ölçekle örneklenir. Her MR sekansı kendi sıfır dışı beyin vokselleriyle standartlaştırılır. Ağın hasta ve görünüme özgü beyin maskesi yalnız açık sekansların desteklerinin birleşimidir. Gizli sekansın kendi normalizasyonu yalnız gerçek hedefi tanımlamak için kullanılır. Açık sekanslar, gizli hedef ve değerlendirme maskesi aynı geometrik dönüşümü alır. Uzman maskesi en yakın komşu yöntemiyle örneklenir.
2. Her açık sekansın 16³ yamaları küçük bir 3B projeksiyonla temsil edilir. Her sekansın 8 × 8 × 8 ızgarasında **512 yama konumu** vardır. Sekans ve konum gömmeleri bu temsile eklenir. Güncel pilotta iki kaynak self-attention katmanı açık sekansları ve yama konumlarını birbirine bağlar. Ardından iki çapraz dikkat bloğu, 256 özellik boyutu ve dört dikkat başıyla hedef temsili hesaplanır. Hedef sekans ile yama konumu sorguyu (`Q`), açık sekansların geçerli yamaları anahtar ve değerleri (`K`, `V`) oluşturur. Tek açık sekansla da birden çok konuma bakılabilir.
3. Her gizli sekansın her 16³ yaması **4 × 4 × 4 = 64 alt bölgeye** ayrılır. Her alt bölge 4 × 4 × 4 voksel içerir. Hedef `y`, o alt bölgedeki geçerli beyin voksellerinin ortalama normalize yoğunluğudur. Kayıp ve puanlamaya gerçek hedefte beyin oranı %50’yi aşan alt bölgeler girer. Aynı hedef için bu destek tüm açık sekans kombinasyonlarında sabittir. Hedefin maskesi ağa verilmez. Kaba çözünürlüğün küçük kontrast odaklarına etkisi ayrıca ölçülür.
4. Hedef sekans başına her alt bölge için iki değer tahmin edilir. `μ` koşullu ortalama, `s` log-varyanstır. Koşullu standart sapma `σ = exp(s/2)` olur. İlk sürüm her alt bölgeyi marjinal Gauss dağılımıyla modeller. Bu hedef, hastaya ait ölçülmüş sekans olmadan tahmin edilebilen **yerel yoğunluk** bilgisini sınar.

| Çıktı | Her gizli sekans için boyut | Kullanım |
|---|---|---|
| Tahmin matrisi | 512 × 128 | Her satırda sabit uzamsal sırayla 64 ortalama ve aynı sırayla 64 standart sapma tutulur. Gerçek hedefle hata ve kalibrasyon burada ölçülür. |
| Özellik tensörü `h_m` | 8 × 8 × 8 × 256 | Hedef sekansın her konumundaki son Transformer temsili. Aşama 2’nin yardımcı koluna adaptör üzerinden verilir. |
| Belirsizlik haritası `U_m` | 8 × 8 × 8 | Her yamada geçerli alt bölgeler üzerinden `sqrt(mean(exp(s)))` hesaplanır. Bu sayı, o yamadaki alt bölge standart sapmalarının karesel ortalamasıdır. |
| Geçerlilik ve kaynak bilgisi | 512 × 64 geçerlilik değeri, çekim ve hedef kimliği, sekans maskeleri | Tümü geçersiz yamanın harita değeri 0 olur ve geçersizlik işareti saklanır. |

`U_m` yoğunluk tahmininin yayılımını özetler. Gizli temsilin hata düzeyi ve ET segmentasyonunun doğruluğu ayrı deneylerde değerlendirilir. İki veya üç sekans eksikse her hedef kendi çıktısını üretir. Tüm sekanslar açıkken yardımcı yol kapalıdır.

**Dikkat matrisleri.** Örneğin T1c gizliyken her başlıkta Q boyutu 512 × 64, K ve V boyutu 1536 × 64 olur. Üç açık sekansın her biri 512 kaynak yaması verir. Geçersiz anahtarlar maskelendikten sonra `A = softmax(Q @ Kᵀ / √64)` ile her sorgu için 1536 ağırlık hesaplanır. `A @ V` hedef yamanın açık MR'lardan topladığı bağlamdır. Dört başlığın Q, K, V ve A değerleri defterin doğrulama örneği hücresinde incelenebilir. [Aşama 1 Jupyter defteri](codebase/A-asama1.ipynb)

## Kayıp ve model seçimi

Gerçekte bulunan ve yapay olarak gizlenen her geçerli alt bölge için Gauss negatif log-olabilirliğinin (NLL) sabit terimi çıkarılmış biçimi kullanılır.

```text
L_alt = 0,5 × [(y − μ)² × exp(−s) + s]
```

Sayısal kararlılık için varyansa pozitif bir alt sınır konur, log-varyansın üst sınırı sayısal taşmayı önler. Sınırlardaki tahminlerin oranı kaydedilir. Önce bir hedef sekansın geçerli alt bölgeleri, sonra bir görünümün geçerli gizli hedefleri ortalanır. Beş hedefli görünüm bir çekime eşit ağırlıkla katkıda bulunur. Eğitim kaybı çekim ortalamalarından hesaplanır. Böylece üç sekansı gizlemek o görünümün toplam ağırlığını üç katına çıkarmaz. Sıfır geçerli hedef içeren birimler kayıp ortalamasının paydasına girmez. Model seçimi doğrulama hastalarında NLL üzerinden yapılır. Aynı ağırlıklarda MAE, aralık genişliği ve kapsama birlikte incelenir.

## Sekanslar arası ilişkiyi sınayan deneyler

| Soru | Karşılaştırma ve ölçüt |
|---|---|
| Basit tahminlerden daha iyi mi? | Sabit sıfır ve en benzer açık sekansı kopyalama tahminlerinin MAE’sini aynı hedef ve destekte ölç. Açık sekansların sabit eşit karışımı ve eğitim hastalarının konuma özgü ortalama atlası da aynı hedefte puanlanır. Her hedef için kopya sırası yalnız eğitim hastalarının ortalama mutlak hatasıyla öğrenilir. Doğrulamada ilk açık kaynak seçilir. |
| Model konumdan fazlasını öğreniyor mu? | Eğitim hastalarından hedef sekans ve konum başına çıkarılan ortalama/varyans haritası ilk referanstır. İkinci referans aynı görüntü kodlayıcısı ve eğitim bütçesiyle çalışan, açık sekansların aynı konumdaki özelliklerini dikkat katmanı kullanmadan birleştiren küçük bir ağdır. Aynı hedeflerde MAE ve NLL karşılaştırılır. İsteğe bağlı olarak yalnız ortalama üreten, MSE ile eğitilen Transformer da MAE üzerinden sınanır. |
| T1c için hangi sekans ek bilgi sağlıyor? | Aynı hastada aynı gizli T1c için T1 → T1 + T2 → T1 + T2 + FLAIR sırasındaki hata farkları ve tahmin aralığı genişlikleri hesaplanır. T1 + FLAIR kolu, FLAIR katkısını yalnız T1 üzerinden ayrıca ölçer. Önce çekim, sonra hasta düzeyinde eşleştirilmiş farklar raporlanır. |
| Tahmin aralıkları hata büyüklüğüyle uyumlu mu? | Doğrulamada ve kilitli testte nominal %90 aralığın (μ ± 1,645σ) gerçek alt bölge ortalamasını kapsama oranı ve ortalama genişliği birlikte verilir. Aynı ölçüler hedef ve kaynak kümesine göre ayrılır. Yama düzeyinde U ve gözlenen mutlak hata ortalaması arasındaki Spearman sıra korelasyonunu hesapla. Sabit dizilerde korelasyon tanımsız kalır. σ gruplarının gözlenen MAE’si ve ortalama kare hatası, grubun tahmin edilen varyansıyla birlikte gösterilir. Geniş aralıklar yüksek kapsama verebildiği için ikisi birlikte yorumlanır. |
| Kontrast tutan odaklarda ne oluyor? | Beyin genelinde, uzman maskesindeki ET ile kesişen alt bölgelerde ve ET dışındaki geçerli alt bölgelerde aynı hatalar raporlanır. ET içeren hasta ve alt bölge sayıları yazılır. ET’siz çekimler genel değerlendirmeye katılır. Aşama 1 modelinin girdileri ve tahmin hedefleri uzman maskesinden bağımsızdır. |
| Özellik ve belirsizlik segmentasyona katkı sağlıyor mu? | Sonraki aşamada C yalnız açık MR’dan üretilen temel segmentasyonu, D aynı modele yardımcı koldan verilen `h_m` katkısını ölçer. E, D’deki aynı kola `U_m` bilgisini ekler. D ve E aynı dondurulmuş Aşama 1 ağırlıkları, eğitim bütçesi, hasta bölmesi ve maskelerle çalışır. Birincil ölçüt yalnız T1c gizliyken ET Dice’dır. |

Doğrulama ve testte dört sekansın 15 boş olmayan görünümü sabittir. Tam görünüm segmentasyona referans sağlar. Kalan 14 görünümde en az bir gizli hedef puanlanır. Her hedef için üç olası kaynak sekansın yedi boş olmayan alt kümesi bulunur. Toplam **28 kaynak kümesi–hedef** sonucu elde edilir. T1c’nin eksik olduğu yedi durum ayrı gösterilir. Birden çok çekimi olan hasta değerlendirmede bir kez ağırlık alır. Model, maske politikası ve değerlendirme kuralları doğrulamada seçildikten sonra kilitli test bir kez çalıştırılır.

## Pilot ve teslim

V2 pilotu 24 eğitim hastasıyla beş epoch çalıştı. Sekiz doğrulama hastasında seçilen ağırlıklar 170 doğrulama hastasının 185 çekiminde değerlendirildi. Kopya ve sıfır referansları, yama düzeyinde Spearman, kapsama ve aralık genişliği raporlanır. Klinik karşılaştırmanın birincil koşulu yalnız T1c’nin gizlendiği görünümdür. Test bölümü son değerlendirme için ayrılmıştır. Önişlenmiş hacimler geometri ve veri sürümüyle anahtarlanan kayıpsız disk önbelleğine yazılır. Colab’da `ONBELLEK` bağlı Drive klasörüne ayarlanabilir. [28 koşulun pilot sonuçları](codebase/sonuclar/pilot-v2/Asama1-tum-kombinasyonlar.md)

### Dört mimarinin karşılaştırması

V3 defterinin varsayılanı 128 ayrı eğitim hastası, 32 ayrı doğrulama hastası ve 20 epoch üst sınırıdır. Beş ardışık epoch doğrulama NLL’si iyileşmeyince eğitim durur. Bölme ve ziyaret seçimi için kullanılan tohum, eğitim tohumundan bağımsızdır. Dört model aynı çekimleri, gizleme görünümlerini ve eğitim ziyaretlerinden belirlenen 243 mm ortak görüş alanını kullanır. Bu ızgarada bir alt bölgenin kenarı yaklaşık 7,6 mm’dir. Önceki pilotun sonuçları 220 mm görüş alanında elde edilmiştir.

`DENEY` seçeneği tek bir mimariyi çalıştırır. `hepsi` seçimi temel Transformer, yalnız yerel ipucu, yalnız karışım ve ikisi birlikte olmak üzere dört koşuyu yürütür. Yerel ipucu hedef sorgusuna aynı konumdaki açık kaynak temsillerini ekler. Karışım başlığı aynı konumdaki açık kaynakların yoğunluklarını toplar ve bir düzeltme ekler. Başlangıçta düzeltme sıfırdır ve her alt bölgede geçerli kaynaklar eşit pay alır. Kaynaklar kendi desteklerinde özetlenir. Gizli hedefin puanlama desteği açık kaynak seçimi boyunca sabittir.

Her koşunun `en_iyi.pt` ve `son.pt` dosyaları ayrıdır. Son kayıtta optimizer, AMP scaler, rastgele sayı durumu ve epoch geçmişi bulunur. Birincil T1c koşulunda beyin ve ET için kopya, eşit karışım ve atlasla eşleştirilmiş hasta düzeyi MAE farkları ve %95 bootstrap aralıkları yazılır. Sabit bir doğrulama grubunda FLAIR içeriği başka bir hastanınkiyle değiştirildiğinde beyin ve ET hataları ayrı hesaplanır. [Çalıştırılacak defter](codebase/A-asama1.ipynb)

M³FeCon, yapay gizlenen MR sekanslarının ölçülmüş özellikleriyle denetlenen bir özellik tahmin kolunu incelemiştir. Mehta ve arkadaşları, sentezlenen MR’a ait belirsizliği segmentasyon için ek girdi olarak sınamıştır. Buradaki 64 alt bölge hedefi, tahmin matrisi ve D–E karşılaştırması projenin deney seçimleridir. [M³FeCon, Şekil 1 ve Tablo 2](https://papers.miccai.org/miccai-2024/paper/0067_paper.pdf) · [Mehta ve ark.](https://pubmed.ncbi.nlm.nih.gov/34543193/)
