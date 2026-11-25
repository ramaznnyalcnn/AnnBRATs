# Eksik MR sekanslarıyla beyin tümörü segmentasyonu

**Güncel proje planı · 22 Kasım 2026 · Teslim 7 Aralık 2026**

Bir hastanın T1, T2 ve FLAIR görüntüleri açıkken, gizlenen kontrastlı T1 (T1c) çekimindeki hangi bölgesel sinyalleri tahmin edebiliyoruz? İkinci sorumuz, bu tahmini ve taşıdığı belirsizliği ayrı girdiler olarak alan bir ağın kontrast tutan tümörü (ET) daha iyi bölütleyip bölütleyemediğidir. İlk teslim **A kısmı**, yani veri, sekanslar arası tahmin ve bu tahminin doğrulanmasıdır. B ve C kısımları segmentasyon ve değerlendirme için sonraki işleri tarif eder.

Zhou ve arkadaşları BraTS 2018'de yalnız T1c gizliyken ET Dice değerini %12,9, dört sekans açıkken %69,1 bildirdi. Aynı iki koşulda tüm tümör (WT) için sonuçlar %85,4 ve %88,1 idi. Bu nedenle birincil koşulumuz **T1 + T2 + FLAIR açık, T1c kapalı**. Kendi modelimizin kazanımını aynı hastalarda yeniden eğiteceğimiz referansa göre ölçeceğiz. [Zhou ve ark., Tablo 1](https://arxiv.org/pdf/2003.08870#page=7)

Bu belge 2 Kasım tarihli geliştirme planındaki yöntem, bölme ve deney kararlarını günceller. Çekim kabulü, maske üretimi ve tahmin matrisinin alanları A protokolünde tanımlıdır. [A kısmı veri protokolü](A-veri-protokolu.md)

## 1. Veri ve deney birimi

- **İlk kohort.** BraTS 2023 Adult Glioma etiketli eğitim paketindeki T1 (T1n), T1c (T1ce), T2 (T2w) ve FLAIR (T2f) çekimlerini kullanacağız. Envanterde hasta, çekim, sekans ve segmentasyon ayrı alanlardır. Dört sekansı ve okunabilir maskesi olan çekimler kontrollü karşılaştırmaya girer. Dosya bütünlüğü, fiziksel uzay, etiket kümesi ve kopyalar kontrol edilir. Aynı hastanın farklı tarihteki geçerli çekimleri korunur. Başka bir kohort eklenirse kaynaklar arası hasta ve çekim eşlemesi önceden yapılır. [BraTS 2023 eğitim paketi](https://www.synapse.org/Synapse:syn51514132)
- **Bölme.** Ayıklamadan sonra benzersiz hastaların **%70’i eğitim, %15’i doğrulama, %15’i test** grubuna ayrılır. Tohum 42 ile hasta listesi sabitlenir. Aynı kişinin tüm çekimleri, yamaları ve farklı maske görünümleri aynı grupta kalır. Hasta ve çekim sayıları bölme başına ayrı yazılır. İki ağ aynı bölmeyi kullanır. Harici etiketsiz çekimler ancak hasta eşleşmesi kontrol edilip eğitim grubuna atandıktan sonra ön eğitime girebilir.
- **Önişleme.** Paketle verilen hizalama ve kafatası ayıklama doğrulanır. N4 uygulanacaksa ihtiyaç ve seçim eğitim pilotunda kaydedilip tüm deneylere aynı şekilde uygulanır. Ortak fiziksel çerçeveden sabit 128³ ızgaraya dönüşüm ve tersi saklanır. MR için sürekli, etiketler için en yakın komşu interpolasyonu kullanılır. Her açık sekans kendi beyin içi yoğunluklarıyla normalize edilir. Gizli görüntünün normalizasyonu yalnız hedef hesabında kullanılır. Kırpma için eğitim çekimlerinin beyin kutularından tek kübik görüş alanı türetilir. Hastaya ait maske her görünümde yalnız açık sekansların sıfır dışı alanlarının birleşimidir. Her sekansın yoğunlukları kendi beyin alanıyla normalize edilir. Uzman tümör maskesi Aşama 1'in girdisinden ve ön işleminden ayrı tutulur.
- **Görünümler.** Eğitimde çekim başına altı görünüm vardır. Birinde hepsi açık, üçünde tek, birinde iki, birinde üç sekans gizlidir. Tek eksiklilerin birinde yalnız T1c kapanır. Diğer seçimler her epoch yeniden örneklenir, çekimler arasında dengelenir ve tohum ile epoch numarasından yeniden üretilebilir. Böylece aynı kişiyi farklı sorularla yeniden kullanırız. Diskteki gerçek mevcudiyet ve bu geçişteki görünürlük ayrı maskelerde tutulur. Aşama 1 hedef bulunan **beş** görünümü, maskeli segmentasyon eğitimi **altısını** kullanır. İlk deneyde açık sekansların bütün yamaları korunur. Ek yama gizleme ayrı bir deney olabilir.
- **Değerlendirme.** Dört sekansın 15 boş olmayan açık kümesi her doğrulama ve test çekimine sabit uygulanır. Dört hedefin her biri için diğer üç sekansın yedi boş olmayan alt kümesi vardır. Bu, tahmin deneyinde **28 açık küme–hedef çifti** verir. Dört sekansın açık olduğu görünüm segmentasyon referansıdır. Yapay gizlemeden elde edilen sonuçlar kontrollü eksiklik için raporlanır.

## 2. Aşama 1 · Sekanslar arası tahmin

Bir hedef sekansın gerçek görüntüsünü saklayıp modeli diğer açık sekanslardan o hedefin bölgesel yoğunluklarını tahmin etmek üzere eğiteceğiz. Bu, uzman etiketi gerektirmeyen **özdenetimli öğrenmedir**. Tüm vakalara aynı ağ uygulanır. Hedef kimliği T1, T1c, T2 veya FLAIR olabilir.

| Bileşen | İlk deneyde uygulama |
|---|---|
| Görüntü temsili | Her 128³ hacim, 16³ voksellik 512 yamaya ayrılır. Açık yamaların 3B konvolüsyonla elde edilen vektörlerine konum ve sekans gömmesi eklenir. |
| Dikkat mekanizması | Sorgu (Q) hedef sekansın kimliği ve yama konumundan kurulur. Açık yama temsilleri iki self-attention encoder katmanından geçerek anahtarları (K) ve değerleri (V) üretir. İki çapraz dikkat bloğu, dört dikkat başlığı ve 256 boyutlu gömme kullanılır. Tek sekans açıkken de farklı uzamsal konumlar kullanılabilir. |
| Gerçek hedef | Gizli sekansın her 16³ yaması 4 × 4 × 4 alt bölgeye ayrılır. Her biri 4³ voksel içerir. Her alt bölgenin hedef sekansa ait beyin voksellerindeki ortalama normalize yoğunluğu alınır. Hedef desteği %50’yi aşan alt bölgeler puanlanır. Hedef başına yamada 64 sayı vardır. |
| Tahmin başlığı | Her alt bölge için koşullu ortalama μ ve log-varyans s üretir. Varyans exp(s), standart sapma σ = exp(s/2) olur. Her hedef sekans için denetim matrisi 512 × 128'dir. Sütunlar önce 64 μ, sonra aynı sırada 64 σ taşır. |
| Segmentasyona teslim | Her gizli sekans için son sorgu temsili hₘ (8 × 8 × 8 × 256), yoğunluk belirsizliği haritası Uₘ (8 × 8 × 8) ve yama geçerlilik maskesi. Uₘ yamadaki geçerli alt bölgelerin ortalama varyansının kareköküdür. Geçersiz yama sıfır ve kapalı geçerlilik bitiyle taşınır. Eksen sırası iki ağda aynı anatomiye karşılık gelmelidir. |

**Aşama 1 mimari karşılaştırması.** Aynı 128 eğitim ve 32 doğrulama hastasında temel ağ, sorguya yerel ipucu ekleyen ağ, öğrenilen kaynak karışımı ve iki eklemeyi birlikte kullanan ağ karşılaştırılır. Karışım sıfır düzeltme ve eşit kaynak payıyla başlar. Birincil koşulda hem T1 kopyası hem sabit eşit karışım hem de eğitim hastalarından çıkarılmış konuma özgü atlas referanstır. Koşu başına üst sınır 20 epoch, erken durdurma sabrı beş epoch’tur. [Çalıştırma ve ölçüm protokolü](A-veri-protokolu.md#dört-mimarinin-karşılaştırması)

**Tahmin kaybı.** Ölçümü elde bulunan ve yalnız modelden saklanan bir alt bölgenin gerçek değeri y için Gauss negatif log-olabilirliğini (NLL) kullanacağız. Aşağıda sabit terim atılmıştır.

```text
s = log(σ²)
ℓ(y, μ, s) = 0,5 × [(y − μ)² × exp(−s) + s]
L_tahmin = ortalama_görünüm(ortalama_gizli_hedef(ortalama_geçerli_alt_bölge(ℓ)))
```

Log-varyans sayısal taşmayı önleyecek şekilde sınırlandırılır ve sınıra yığılan tahminlerin oranı izlenir. Tam görünüm, beyin dışı alt bölge ve gerçekte hiç çekilmemiş sekans bu kayba katkı yapmaz. Üç sekansı gizlenen görünüm, tek sekansı gizlenen görünümle eşit ağırlık alır. Gizli görüntü yalnızca hedefi üretir. Tahmin anında ağ açık sekansları ve hangi sekansın istendiğini görür.

### Aşama 1'in başarı ölçütleri

| Soru | Aynı doğrulama hastalarında yapılacak karşılaştırma |
|---|---|
| Basit tahminler ne kadar başarılı? | Sıfır tahmini ve yalnız eğitim hastalarında sıralanan en benzer açık sekansı kopyalama ile model MAE’sini aynı destek üzerinde karşılaştır. |
| Hastanın görüntüsü konum bilgisinin üzerine ne katıyor? | Eğitim hastalarından hedef sekans ve konum başına bir ortalama ve varyans hesapla. Bu sabit atlas tahmini ile ağı aynı geçerli hedeflerde MAE ve NLL ile karşılaştır. |
| Çapraz dikkat ne katıyor? | Aynı yama kodlayıcısı, maskeler ve eğitim bütçesiyle açık sekansların aynı konumdaki özelliklerini dikkat katmanı kullanmadan birleştiren ağ ile Transformer'ı karşılaştır. İsteğe bağlı ikinci kontrol, aynı Transformer'ın yalnız ortalama üreten MSE sürümüdür. |
| Hangi sekans T1c'yi tahmin etmeyi kolaylaştırıyor? | Aynı çekimde gerçek T1c sabitken T1, T1 + T2, T1 + FLAIR ve T1 + T2 + FLAIR girdilerinin MAE farklarını eşleştir. Beyin genelini, ET ile kesişen alt bölgeleri ve ET dışındaki beyin alt bölgelerini ayrı göster. Hasta ve geçerli alt bölge sayılarını ekle. |
| Belirsizlik doğru ölçekte mi? | Her geçerli alt bölgenin μ ± 1,645σ aralığının gerçek değeri kapsama oranını ve ortalama genişliğini birlikte raporla. Nominal kapsama %90'dır. Ayrıca geçerli yamalarda belirsizlik ile gerçek yama hatasının Spearman korelasyonunu ölç. Ayrıca küçük ve büyük σ gruplarında gerçek hatayı, yama düzeyinde Uₘ² ile ortalama kare hatayı karşılaştır. Sonuçları hedef, açık sekans kümesi ve ET kesişimine göre özetle. |

Yoğunluk tahmininin belirsizliği, gizli özelliklerin doğruluğuna veya ET sınıf olasılığına doğrudan çevrilemez. İlk soru, ölçülmüş yoğunluklarla sınanır. Bu haritanın segmentasyondaki değeri ise aşağıdaki D ve E deneylerinde ölçülür. Hasta karşılaştırmalarında önce her çekim için özet alınır, sonra aynı hastanın çekimleri birleştirilir. Attention ağırlıkları görselleştirilebilir. Bir sekansın katkısı için kanıt, o sekans açıldığında eğitim dışında tutulan hastalardaki tahmin hatasının nasıl değiştiğidir.

## 3. Aşama 2 · Tahminin segmentasyona bağlanması

Zhou tabanlı ağda dört sekansa özgü 3B encoder, bottleneck'te korelasyon bloğu, kanal ve uzamsal dikkatle füzyon ve derin denetimli bir decoder bulunur. Dinamik sürümde korelasyon ağırlıkları 1 × 1 × 1 konvolüsyonla her konum için öğrenilir. Aşama 1'in seçilen ağırlıkları dondurulur. D ve E'nin eğitim, doğrulama ve testinde bu ağ çıkarım modunda, aynı görünür girdilerle çalışır.

1. **Gerçek görüntü yolu.** Mevcutluk maskesi hangi sekansların açık olduğunu belirtir. Açık sekansların encoder çıktıları ve yüksek çözünürlüklü skip bağlantıları korunur. Dinamik korelasyonda hedef sekans i için kaynaklar, i dışındaki açık sekanslardır. Kaynak varsa softmax yalnız bu kümede uygulanır. Tek açık sekans i ise kendi temsili doğrudan aktarılır. Gizli bir hedef için tek açık kaynağın ağırlığı 1 olur. Birden fazla sekans açıkken her açık sekansın kendi özelliği ile diğer açık sekanslardan ağırlıklı üretilen korelasyon özelliği birleştirilir. Bu açık sekans temsilleri kanal ve uzamsal füzyonla R’yi verir. Gizli hedef için üretilen Fₘ, C–E’nin hizalama kaybında kullanılır. Eksik yüksek çözünürlüklü skip sıfır ve mevcutluk maskesiyle temsil edilir.
2. **Tahmini özellik yolu.** Her gizli hedef için 1 × 1 × 1 adaptör hₘ'yi bottleneck kanal sayısına dönüştürür. Bu özellik ayrı bir koldan, gerçek özellikler birleştirildikten sonra decoder girişine eklenir. Yardımcı kol yalnız gizli hedeflerin geçerli yamalarında etkinleştirilir. Böylece gerçek sekansları seçen maske yardımcı özelliği yanlışlıkla sıfırlayamaz. Dört sekans açıkken yardımcı katkı tam sıfırdır.
3. **Belirsizliğin rolü.** D ve E aynı boyutlu, öğrenilebilir bir kapı kullanır. Kapı gerçek birleşik özelliği, uyarlanmış tahmini özelliği, hedef kimliğini ve mevcutluk bilgisini görür. D'de belirsizlik girişine sabit sıfır, E'de geçerli Uₘ verilir. Kapı tahminin katkısını konuma göre ağırlıklandırır. Tek başına yüksek Uₘ bir bölgeyi silmez.

```text
R(p) = açık görüntülerden üretilen birleşik bottleneck özelliği
aₘ(p) = Adapterₘ(hₘ(p))
uₘ(p) = D için 0, E için Uₘ(p)
gₘ(p) = sigmoid(Kapı(R(p), aₘ(p), uₘ(p), mevcutluk, hedefₘ))
Z(p) = R(p) + toplam[gₘ(p) × aₘ(p)] / max(1, geçerli gizli hedef sayısı)
```

Toplam yalnız o konumdaki geçerli gizli hedefleri içerir. C modelinde decoder girdisi R, D ve E'de Z'dir. Pilot kabul kontrolünde, açık MR ve maskeler sabitken yalnız hₘ değiştirildiğinde D'nin Z çıktısı değişebilmeli. Kontrollü, sıfır olmayan kapı ağırlıklarıyla E'nin Uₘ girdisinden Z'ye bağlantısı da sınanır. Gizli gerçek görüntünün yalnız hedef kopyasını değiştirmek hiçbir modelin ileri yönlü tahminini etkilememeli.

**Segmentasyon kaybı.** Zhou'nun Dice + ortalama mutlak hata kaybını temel alacağız. Projedeki uygulamada L_MAE, tahmin edilen sınıf olasılıkları ile aynı ızgaradaki sınıf hedefleri arasındaki ortalama mutlak farktır. C–E için dinamik korelasyonun gizli sekans temsili Fₘ, eğitimde gerçek sekans encoder çıktısına yaklaştırılır.

```text
L_seg = L_Dice + L_MAE
L_hizalama = ortalama ||Fₘ − stop_gradient(fₘ)||²
L_aşama2 = L_seg + λ × L_hizalama
```

Hizalama yalnız gerçek ölçümü olan, yapay gizli hedeflerde hesaplanır. Hedef yoksa terim sıfırdır. Öğretmen çıktısı fₘ ayrı bir hedef geçişinde, gradyan ve katmanların hareketli istatistikleri kapalıyken üretilir. Öğrenciye, skip bağlantılarına veya kapıya aktarılmaz. C, D ve E aynı Fₘ kaybını ve doğrulamada C ile seçilen aynı λ'yı kullanır. Adaptörler D ve E'de segmentasyon kaybıyla öğrenir. Böylece D ve E arasındaki tek deneysel değişken Uₘ bilgisidir.

## 4. Karşılaştırmalar ve raporlama

| Deney | Eğitim ve çıkarım | Hangi soruyu yanıtlar? |
|---|---|---|
| A · Zhou uyarlaması | Tam sekanslarla eğitim. Testte eksik kanalı en benzer açık sekansla doldurma. Makale eşleme ölçütünü vermediği için projede hedef–kaynak sırası yalnız eğitim hastalarının hizalı beyin içi Pearson korelasyonundan belirlenip sabitlenir. | Kendi kohortumuzdaki karşılaştırma başlangıcı nedir? |
| B · Eksiklikle eğitim | Aynı temel segmentasyon ağı. Eğitimde altı görünüm, eksik girdi ve skip için sıfır + mevcutluk maskesi. Çıkarımda aynı girdi kuralı. | Eksikliği eğitimde gösterip çıkarımda açıkça işaretlemenin **birlikte** etkisi nedir? |
| C · Dinamik korelasyon | B + konuma bağlı ağırlıklar ve gizli gerçek özellik üzerinden L_hizalama. | Dinamik korelasyon ve hizalama birlikte ne katar? |
| D · Tahmini özellik | C + dondurulmuş Aşama 1'den hₘ, kapının belirsizlik girişi sıfır. | C'ye göre sekanslar arası temsil yararlı mı? |
| E · Tahmini özellik ve belirsizlik | D ile aynı yapı, kapıya Uₘ verilir. | E − D farkı, yoğunluk belirsizliğinin ek katkısı nedir? |

**Adil karşılaştırma.** Aynı hasta listesi, veri dönüşümleri, test görünümleri ve segmentasyon optimizasyon adımı bütçesi kullanılır. A için tam görünüm B–E ile aynı adım sayısına kadar yeniden örneklenir. D ve E aynı Aşama 1 checkpoint'inden, aynı segmentasyon başlangıç ağırlıklarından, aynı tohumdan ve aynı örnek sırasından başlar. Model seçme kuralı ve izin verilen adım sayısı ortaktır. Ön eğitim maliyeti ayrıca raporlanır. Tek tohum kullanılırsa bu durum sonuç tablosunda belirtilir. Süre elverirse D ve E birlikte ek tohumlarla tekrarlanır.

**Birincil sonuç.** T1 + T2 + FLAIR açıkken ET Dice'ı A–E için aynı test hastalarında hesapla. D − C ve E − D farklarını Dice yüzde puanı olarak ayrıca yaz. Mümkünse bu farkların %95 güven aralığını hasta düzeyinde eşleştirilmiş bootstrap ile ver. D ve E birlikte tamamlanmadan belirsizliğe özgü bir kazanım raporlanamaz.

**İkincil sonuçlar.** WT, tümör çekirdeği (TC) ve ET için Dice (%) ve HD95 (mm) ver. BraTS 2023 maskesinde WT = {1, 2, 3}, TC = {1, 3}, ET = {3}. Tam dört sekansı, T1c'nin kapalı olduğu yedi görünümün eşit ağırlıklı ortalamasını, 15 görünümün tek tek sonuçlarını, makro ortalamayı ve en kötü görünümü göster. HD95'i kaydedilen uzamsal dönüşümle özgün fiziksel ızgarada hesapla. Proje ölçüm kuralı olarak iki maske boşsa Dice = 1, yalnız biri boşsa Dice = 0 alınır. HD95 her iki yüzeyin bulunduğu vakalarda hesaplanır. Her koşul için boş maske sayıları, HD95 paydası ve gerçek ET içeren hastalardaki Dice ayrıca verilir. Ayarlar ve checkpoint'ler doğrulamada sabitlenince ayrılmış test kümesi bir kez değerlendirilir.

## 5. Uygulama sırası ve teslimler

| Tarih (2026) | İş ve bitiş ölçütü |
|---|---|
| 22–23 Kasım | **A · Veri.** Çekim envanteri, kopya ve dışlama kaydı, %70/%15/%15 hasta listeleri ve maske tablosu hazır. Bölmeler arasında hasta çakışması sıfır. |
| 24–26 Kasım | **A · Küçük eğitim pilotu.** Eğitim grubundan birkaç tam çekimde şekilleri, gizli hedef sızıntısını, tek açık sekansı ve tümü açık durumu sınama. Colab’da iki pilot epoch boyunca adım süresi ve tepe GPU belleği ölçülür. Drive’a kaydedilen checkpoint ile eğitimin kaldığı adımdan sürdüğü doğrulanır. D ve E'nin bağlantı testi sentetik tensörle ayrıca yapılabilir. |
| 27–30 Kasım | **A · Tahmin ve doğrulama.** Atlas tahmini ve dikkat katmanı içermeyen ağ ile karşılaştırma, hedef başına hata, ET alt bölge analizi ve kapsama–genişlik grafiği. Aşama 1 için ilk bütçe üst sınırı 30 epoch'tur. Seçim doğrulama NLL'sine göre yapılır, kalibrasyon ayrıca raporlanır. **B ·** Aynı veri bölmesi hazır olduğunda Zhou uyarlaması paralel hazırlanabilir. |
| 1–3 Aralık | **B · Segmentasyon.** A–E için adım bütçesini pilot süresine göre sabitle. Başlangıç referansı Zhou'daki Adam, 5 × 10⁻⁴ ve 50 epoch'tur. Karşılaştırmalara aynı adım tavanını uygula. Birincil doğrulama ET Dice ile checkpoint seç. 3 Aralık kod dondurma hedefidir. |
| 4–6 Aralık | **C · Ölçüm ve sunum.** Tamamlanan koşulların sabit 15 görünümle testi, eşleştirilmiş farklar, örnek görüntüler, rapor ve 15 dakikalık sunum provası. |
| 7 Aralık | Kullanılan hasta listelerinin kimliksiz özeti, yapılandırmalar, checkpoint bilgileri, sonuç tabloları, rapor ve sunum teslimi. |

İlk pilotta bellek veya süre yetersizse önce batch boyutu 1, karma hassasiyet ve sorguları gruplar halinde işleme ölçülür. 128³ ızgarayı ve iki ağ arasındaki arayüzü koruyarak yeni süre tahmini yapılır. Dondurulmuş ağın her geçişinin maliyeti ölçülür. Sabit doğrulama ve test görünümleri önbelleğe alınırsa kayıt anahtarı çekim, açık sekans maskesi, uzamsal dönüşüm ve checkpoint'i içerir.

**Süre daralırsa** A kısmının hasta bazlı hata ve kalibrasyon sonuçları önce tamamlanır. Segmentasyonda C–D–E aynı bütçeyle karşılaştırılabilecek şekilde planlanır. D yetişirse özellik katkısı ölçülebilir. E yetişmezse belirsizliğin segmentasyon etkisi açık araştırma sorusu olarak raporda kalır. Ek yama gizleme, ilave tohumlar ve daha derin ağlar temel karşılaştırmalardan sonra gelir.

Kodda veri hazırlığı ve görünüm üretimi `data/`, tahmin ağı `stage1/`, segmentasyon ve füzyon `model/`, ölçüm ve görseller `eval/` altında toplanır. `configs/` altında her deneyin maskeleme, dinamik korelasyon, Aşama 1, belirsizlik ve λ ayarları saklanır.

**Ekip arayüzü.** Veri sorumlusu açık MR'ları, mevcutluk ve geçerlilik maskelerini, tahmin matrisini ve dondurulmuş Aşama 1 checkpoint'ini teslim eder. Segmentasyon sorumlusu bunları kabul eden tek çıkarım hattını ve her yapılandırmanın checkpoint'ini sağlar. Değerlendirme sorumlusu aynı çekimde açık sekansları, tahmin edilen sinyali ve belirsizliği, uzman etiketini ve model segmentasyonunu yan yana gösterir. Deneyler çalıştırıldığında önceden belirlenen ölçütlere sonuç girilir.

## 6. Yöntemin araştırma dayanağı

- **Sekans gizleyerek ön eğitim.** M³AE, 3B U-Net tabanlı bir ağda sekans ve yama gizleyerek ön eğitimi sınadı. MultiMAE for Brain MRIs, Transformer ile sekanslar arası yeniden oluşturmayı çalıştı. UniME, maskeli ViT ön eğitimiyle öğrenilen temsili ikinci aşamada sekansa özgü CNN'lerle birleştirdi. İki bloklu modelimizin gerektirdiği kapasiteyi ve ek yama gizlemenin etkisini kendi verimiz belirleyecek. [M³AE](https://arxiv.org/abs/2303.05302) · [MultiMAE for Brain MRIs](https://arxiv.org/abs/2509.11442) · [UniME](https://arxiv.org/abs/2604.22177)
- **Eksik özellik ve belirsizlik.** M³FeCon, gizli sekansların özelliklerini açık sekanslardan yeniden kurup segmentasyonda kullandı. Mehta ve arkadaşları, sentezlenen MR'a ait belirsizliği sonraki segmentasyon ağına ek girdi olarak verdi. UAF-AIMM'nin ana deneyi eksik T1ce üzerinedir. Tablo 6 tam girişe ek olarak dört tek-eksik ve iki çift-eksik koşulu da inceler. Projemizde bölgesel yoğunluk kalibrasyonunu ve E − D farkını ayrı sınayacağız. [M³FeCon, Şekil 1 ve Tablo 2](https://papers.miccai.org/miccai-2024/paper/0067_paper.pdf) · [Mehta ve ark.](https://pubmed.ncbi.nlm.nih.gov/34543193/) · [UAF-AIMM, Tablo 6](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1828237/full#T6)
- **A kısmında hedef seçimi.** Tampu ve arkadaşları, dört MR sekansıyla doku haritası eklemenin anlamlı genel faydasını bulmadı. Azaltılmış giriş deneyinde WT için fayda bildirdi. Bu projede CatBoost/GMM ile doku sınıflaması yerine açık ve gizli sekanslar arasındaki tahmin edilebilirliği seçmemizin gerekçesi, araştırma sorusunun bunu doğrudan gerektirmesidir. Maskeli ön eğitim ve eksik modalite telafisine ilişkin diğer örnekler BM-MAE ve UniMRSeg'dir. [Tampu ve ark.](https://arxiv.org/abs/2010.13460) · [BM-MAE](https://arxiv.org/abs/2505.00568) · [UniMRSeg](https://arxiv.org/abs/2509.16170)
