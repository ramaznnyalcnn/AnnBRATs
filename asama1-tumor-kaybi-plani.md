# Aşama 1 · Tümöre duyarlı kayıp ve temsil planı

**25 Kasım 2026 · Teslim 7 Aralık 2026**

Aşama 1'in tam koşuları (karisim, karisim-duzenli, karisim-et, dikkatsiz) bütün beyinde makul hata verdi, ancak tümörde ve özellikle kontrast tutan tümörde (ET) zayıf kaldı. Bu plan, uzman tümör maskesini **yalnız kayıpta** kullanarak modelin tümöre katkı sağlayabilecek bölgeleri daha iyi öğrenmesini ve Aşama 2'ye giden temsilin tümör bilgisini taşımasını hedefler. Model maskeyi hiçbir zaman girdi olarak görmez. Aşama 1'in görevi değişmez: gizli sekansın yoğunluğunu tahmin eder, tümörü bölütlemez. [İki aşamalı proje planı](guncelleme-iki-asamali-yapi.md) · [A kısmı protokolü](A-veri-protokolu.md)

## Teşhis

1. **Kayıp tümörü ayırt etmiyor.** Gauss NLL bütün geçerli alt bölgelerin düz ortalamasıdır. Tümör alt bölgelerin %5,9'u, ET %1,2'sidir (185 doğrulama çekimi). Tümörde yapılan hata toplam kayba az yansır. `karisim-et` adımındaki etiketsiz anomali ağırlığı bunu düzeltmedi (ET MAE 0,797, `karisim-duzenli`'de 0,774).
2. **Kopyalama kusuru.** `karisim` sürümünde μ = r + c'dir. r, h'den doğrusal okunan düzeltme, c ise açık sekansların alt bölge ortalamalarından öğrenilen ağırlıklarla alınan kopyadır. Model ET'de açık sekansın tümör parlaklığını taşır: gerçek T1 ET'de z ≈ 0 iken T1c'den +0,71, FLAIR'den +1,57 tahmin edilir. T1c + T2 + FLAIR → T1 koşulunda ET MAE'si 1,822'dir, sıfır tahmini 0,456 verir. Çıkarımda atlasa çekmek 28 koşul ortalamasında beyin MAE'sini 0,472'den 0,401'e, ET MAE'sini 1,060'tan 0,865'e indirir. Bu bir analizdir, Aşama 2 girdisi değildir. Atlasa çekilen görüntüde tümör sinyali zayıflar.
3. **Aşama 2'ye giden h_m tahminin tamamını taşımıyor.** c terimi h'nin dışında eklenir. 10 doğrulama çekiminde gerçek değerle korelasyon, T1 + T2 + FLAIR → T1c için μ'de +0,54, r'de +0,33'tür. ET'de aynı değerler +0,28 ve +0,19'dur.
4. **Temsil zayıf.** Ağın ilk katmanı `Conv3d(1, 256, kernel=16, stride=16)` ile 16³ = 4096 vokselli yamayı tek doğrusal adımda 256 sayıya indirir. Yerel öznitelikli küçük bir MLP bütün beyin MAE'sinde iki Transformer'ı da geçer (aşağıdaki ölçüm).
5. **h segmentasyon için eğitilmedi.** h'nin tek görevi 4³ vokselli 64 alt bölgenin ortalamasını ve varyansını doğrusal bir çıkışla vermektir.

Eksen sırası doğrulandı: yama sırası, alt bölge sırası ve h_m'nin (8, 8, 8) ızgarasına açılması aynı anatomiye karşılık gelir. Sorun hizalamada değil, temsilin içeriğindedir.

## Ön ölçüm · yerel referans ve ağırlık tavanı

Aynı 16 yerel öznitelik (açık sekansların alt bölge ortalaması, 3³ ve 5³ komşuluk ortalaması, yerel standart sapma, konum) ile küçük bir MLP 150 eğitim çekiminde eğitildi, 60 doğrulama çekiminde ölçüldü. Tek tohum.

| Koşul · bütün beyin MAE | MLP (NLL) | karisim-duzenli | dikkatsiz |
|---|---|---|---|
| T1 + T2 + FLAIR → T1c | 0,294 | 0,315 | 0,400 |
| T1 → T1c | 0,317 | 0,344 | 0,393 |
| T1c + T2 + FLAIR → T1 | 0,251 | 0,311 | 0,420 |
| T2 → FLAIR | 0,361 | 0,514 | 0,466 |

Birincil koşulda ET MAE'si karisim-duzenli'de 1,400, dikkatsiz'de 1,388, MLP'de 1,434, sıfır tahmininde 1,730'dur.

**Tam 28 koşul taraması (185 doğrulama çekimi, 25 Kasım).** Ortalamada `dikkatsiz` önde görünür: bütün beyin MAE'si 0,444 (karisim-duzenli 0,472), ET MAE'si 0,920 (1,060), en iyi basit referansı geçen koşul 15 (12). Fark koşul türüne göre ters yönlüdür:

- İkiz sekansın açık olduğu koşullarda karisim-duzenli açıkça iyidir. T1 + T2 + FLAIR → T1c'de beyin MAE'si 0,320'ye 0,413, ET MAE'si 0,774'e 0,843. T1c + T2 + FLAIR → T1'de beyin 0,316'ya 0,428.
- İkizi olmayan koşullarda karisim-duzenli kopyalayarak çöker. T2 → T1'de beyin MAE'si 0,746, T1 → T2'de 0,688. dikkatsiz aynı koşullarda 0,487 ve 0,424 verir. T1 hedefinde ET MAE'si 1,192'ye 0,515.
- dikkatsiz'in bütün beyin MAE'si her hedefte en iyi basit referansa çok yakındır (örneğin T1c hedefinde 0,413'e 0,405). Kopyalamaz ama açık sekanslardan az bilgi çeker ve tümör parlaklığını düşük tahmin eder (kopya testi, FLAIR hedefinde ET sapması yaklaşık −1,4).

Ortalamadaki üstünlük bu nedenle dikkatsiz'in daha çok bilgi çıkarmasından değil, karisim-duzenli'nin ikizsiz koşullardaki kopya çöküşünden gelir. Hedef, karisim-duzenli'nin ikizli koşullardaki başarısını kopyasız elde etmektir. `dikkatsiz` başlangıç noktası olarak seçilmez, 28 koşul tablosunda referans olarak kalır.

Aynı MLP'de dinamik ağırlık (aşağıda) ağırlıksız L1 eğitimine göre birincil koşulda ET MAE'sini 1,618'den 1,430'a, T2 → FLAIR'de tümör MAE'sini 1,021'den 0,773'e, ET MAE'sini 1,090'dan 0,878'e indirdi. Bütün beyin maliyeti +0,011 ve +0,015'tir. T1 hedefinde ve tek açık sekanslı T1 → T1c'de kazanç yoktur. Ağırlık bilgi yaratmaz, açık sekanslarda iz bırakan tümör bilgisini öne çıkarır.

## Değişiklikler

**1. Tümör olasılığına göre dinamik kayıp.** Her alt bölgenin ağırlığı iki parçanın ortalamasıdır.

```text
w_olasılık = p_tümör(konum) / ortalama p_tümör          # eğitim maskelerinden konum atlası, her hastada aynı
w_gerçek   = 1 + 4 · pay_tümör + 4 · pay_ET              # bu çekimin uzman maskesi
w          = (w_olasılık + w_gerçek) / 2
```

Konum atlası düzdür (tümör olasılığı en fazla 0,225, gerçek tümörde tümör dışından 1,7 kat yüksek). Bu parça yanlılık üretmez ama tek başına zayıftır. Gerçek tümör parçası asıl etkiyi verir. Ortalama, tümörün kayıptaki payını %5,9'dan yaklaşık %20'ye çıkarır.

Yanlılık ve ezberleme önlemleri:

- Ağırlık yalnız μ'nün hata terimine uygulanır. σ'yı öğreten NLL ağırlıksız kalır, böylece kalibrasyon gerçek veri dağılımına göre yapılır.
- Ağırlık ısınmayla açılır: ilk epoch'larda w = 1, sonra hedef değere doğrusal olarak çıkar. Model önce bütün beyni öğrenir.
- ET'de eğitim ile doğrulama farkı her epoch izlenir.

**2. Tümör sondası (eğitime girmez).** Eğitim bittikten sonra, gradyan geçirmeden, h_m'nin üzerine doğrusal bir sonda kurulur ve ET, nekroz ve ödem payı okunur. Sonda temsilin tümörü taşıyıp taşımadığını ölçer, modeli değiştirmez. Tümör kafası eğitime girerse Aşama 1 kaba bir segmentasyon ağına dönüşür ve Aşama 2'deki D − C farkı sekanslar arası tahminin katkısını değil ikinci bir bölütleyicinin katkısını ölçer.

**3. CNN gövdesi.** Tek doğrusal yama katmanı yerine üç ya da dört katmanlı, adımlı küçük bir 3B CNN kullanılır (128³ → 64³ → 32³ → 16³ → 8³). Transformer bu gövdenin 8³ çıktısını token olarak alır. CNN yerel dokuyu, Transformer sekanslar arası ve uzak ilişkileri öğrenir. Ön ölçüm en büyük kaybın burada olduğunu gösterdiği için bu değişiklik önceliklidir.

**4. Kopya yolunun kaldırılması.** Tahminin tamamı h'den gelir. Bu, teslim sorununu giderir ve dikkatin kopyadan ayrı katkısını ölçer.

**5. Teslim.** Aşama 2'ye h_m, U_m, yama geçerlilik maskesi ile μ ve σ haritaları verilir. D deneyinin tanımı buna göre güncellenir.

## Sızıntı ve kopya güvenceleri

Etiket kayba girdiği için iki tehlike baştan kapatılır: etiketin veya gizli sekansın girdiye ya da değerlendirmeye sızması, ve modelin açık sekansı kopyalaması. Her güvence bir otomatik test ya da ölçümle bağlanır. Test geçmeden eğitim başlamaz.

**Veri kopyası ve hasta ayrımı (25 Kasım'da doğrulandı).** Envanterdeki voksel içerik özetleri (sha256) 1251 çekimin beş hacminde (T1, T1c, T2, FLAIR, maske) tekildir. Hiçbir hasta birden fazla bölmede değildir. Aynı hastanın bütün çekimleri aynı bölmededir. Bu iki denetim eğitim hücresinin başında `assert` olarak tekrarlanır.

**Etiket ve gizli sekans sızıntısı.**

1. Ağın `forward` imzası maske ya da gizli sekans almaz. Girdi yalnız açık sekansların hacimleri ve kendi beyin maskeleridir. Normalizasyon her açık sekansın kendi istatistiğiyle yapılır, gizli sekansın normalizasyonu yalnız hedef hesabındadır.
2. **Değişmezlik testi:** aynı açık girdiyle ağ iki kez çalıştırılır. İkincisinde gizli sekans ve uzman maskesi gürültüyle değiştirilir. μ, s ve h bit düzeyinde aynı çıkmalıdır.
3. Ağırlık yalnız kayıp fonksiyonunda hesaplanır. Konum atlası yalnız eğitim çekimlerinden kurulur (`egitim_referanslari` ile aynı `assert`).
4. Test maskeleri önbelleğe alınmaz ve okunmaz. `hacim(c, "seg")` test çekimleri için son değerlendirme bayrağı açık değilse hata verir. Test bir kez, son modelle kullanılır.
5. Model seçimi doğrulama hastalarında, önceden sabitlenmiş ölçütle yapılır. Kayıp ağırlığı seçim ölçütüne girmez.

**Aşama 1'den Aşama 2'ye sızıntı.** Aşama 1 eğitim hastalarının maskelerini kayıpta gördüğü için bu hastalardaki çıktısı test hastalarındakinden iyimserdir. Aşama 2 bu çıktıyla eğitilirse fazla güveni öğrenir. Bu nedenle **iki katlı çapraz üretim** uygulanır.

- Eğitim hastaları iki yarıya bölünür (hasta düzeyinde, tohum 42, ET oranı dengeli). Aşama 1 her yarıda ayrı eğitilir (model A ve B).
- Aşama 2'nin eğitim girdisi her hasta için o hastayı görmemiş modelden gelir: A yarısının girdisi B'den, B yarısınınki A'dan.
- Doğrulama ve test girdisi iki modelin μ ve σ tahminlerinin birleşimidir (μ ortalaması, σ iki Gauss karışımının standart sapması).
- h_m iki modelde farklı gizil uzaylarda olduğu için katlar arasında karıştırılamaz. Çapraz üretimde Aşama 2'ye μ, σ ve U_m haritaları verilir. h_m yalnız ek bir deney olarak, tam modelden ve kayma uyarısıyla kullanılabilir.
- Maliyet yarım veriyle iki eğitimdir, yaklaşık bir tam eğitime eşittir.

**Kopya.**

1. **Mimari:** karışım yolu kaldırılır. Açık sekansların yoğunluğundan çıkışa doğrudan bir yol yoktur. Çıkış katmanı yalnız h'yi görür. Yapılandırmada `KARISIM=False` olduğu `assert` ile denetlenir.
2. **Davranış testi:** öğrenen bir ağ kopyalamayı yine de öğrenebilir. Bu yüzden her koşulda ET alt bölgelerinde iki kopya ölçüsü hesaplanır:
   - sapma = ortalama(μ − y);
   - eğim oranı = β(μ | açık sekans) / β(y | açık sekans), yani tahminin açık sekansa gerçek değerden ne kadar fazla bağlı olduğu.
   Kopyalayan modelde sapma pozitif ve büyük, eğim oranı 1'in çok üstündedir. Referans `karisim-duzenli`'dir: gerçek T1 ET'de z ≈ 0 iken T1c → T1'de +0,71, FLAIR → T1'de +1,57 tahmin eder. Kabul ölçütü bütün koşullarda |sapma| ≤ 0,25 ve eğim oranı ≤ 1,5'tir.
3. Dinamik kayıp ET'de yanılmayı pahalı kıldığı için kopyalamayı ayrıca cezalandırır.
4. Kopya ölçüleri `karisim-duzenli`, yerel MLP ve yeni model için aynı tabloda raporlanır.

## Deney sırası

| Adım | İş | Yer ve süre |
|---|---|---|
| 0 | `dikkatsiz` tam değerlendirmesi (eleme kararının 28 koşulda teyidi) | Yerel, 25 Kasım |
| 1 | Eğitim ve doğrulama çekimlerinin uzman maskelerinin önbelleğe alınması | Yerel CPU, 25 Kasım |
| 2 | Dinamik kayıp, CNN gövdesi ve kopyasız çıkış kodu. Sızıntı testleri (değişmezlik, test maskesi kilidi, veri kopyası `assert`'leri), kopya ölçüsü hücresi, duman testi | 26 Kasım |
| 3 | Pilot karşılaştırma (128 eğitim, 32 doğrulama hastası): a) yalnız dinamik kayıp, b) dinamik kayıp + CNN gövdesi. Yerel MLP referans olarak aynı hastalarda ölçülür. Kopya ölçüleri her kolda | Colab, 27 Kasım |
| 4 | Kazanan yapılandırmanın iki katlı çapraz eğitimi (A ve B) ve tümör sondası | Colab, 28–29 Kasım |
| 5 | Aşama 2 girdilerinin çapraz üretimi, dışa aktarımı ve Colab'a taşınması | 30 Kasım |

Önbellek 3,3 GB'tır ve Colab'a taşınabilir. Takvim 1–3 Aralık segmentasyon penceresine yetişir ancak pay bırakmaz.

## Başarı ölçütleri

Ölçütler deneyden önce sabittir.

- Yeni model bütün beyin MAE'sinde yerel MLP referansını her koşulda geçmelidir.
- T1 + T2 + FLAIR → T1c koşulunda ET MAE'si 1,40'ın ve ET korelasyonu +0,28'in (karisim-duzenli) üzerinde iyileşmelidir.
- Tümör sondası h_m'den ET payını karisim-duzenli'nin h_m'sinden daha iyi okumalıdır.
- 28 koşulda ET ve ödem MAE'si ile en iyi basit referansı geçen koşul sayısı raporlanır.
- Bütün beyin MAE'si karisim-duzenli'ye göre en fazla 0,01 kötüleşebilir.

## Riskler

- **Fiziksel sınır.** Kontrast tutulumu kontrastsız görüntülerde bulunmaz. T1c hedefinde ET'de hiçbir model sıfır tahmininin yaklaşık %20 altına inemedi. En büyük kazanç ödem, nekroz ve T1c dışı hedeflerde beklenir.
- **Yarım veriyle eğitim.** Çapraz üretimde her Aşama 1 modeli eğitim hastalarının yarısını görür ve tam modelden biraz zayıf olabilir. Bu, sızıntısız girdi için ödenen bedeldir. Pilotta yarım veri ile tam veri arasındaki fark ölçülüp raporlanır.
- **h_m'nin rolü.** Çapraz üretim h_m'yi ana hattan çıkarır. D deneyi μ, σ ve U_m haritalarıyla tanımlanır. Bu, [proje planındaki](guncelleme-iki-asamali-yapi.md) D tanımından bir sapmadır ve raporda gerekçesiyle yazılır.
- **Zaman.** CNN gövdesi en pahalı değişikliktir. Takvim kayarsa önce dinamik kayıp ve kopyasız çıkışla tam eğitim yapılır, CNN gövdesi ek deney olarak kalır.
