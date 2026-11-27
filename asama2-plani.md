# Aşama 2 planı: eksik sekansla segmentasyon

Taslak, 26 Kasım 2026. Kararlar kullanıcıyla birlikte verildi; kod birlikte yazılacak.

## Soru

Aşama 1'in gizli sekans tahmini (μ) ve belirsizliği (σ), eksik sekanslı segmentasyona net katkı sağlıyor mu?

## Verilen kararlar (26 Kasım akşamı)

| Konu | Karar |
|---|---|
| Model sayısı | Üç: B (yalnız açık sekanslar), B+μ, B+μ+σ. Aynı mimari, aynı tohum, aynı gizleme sırası, aynı epoch kuralları |
| Rastgele gizleme | Gizlenen sekans sayısı 0/1/2/3 için olasılık %10/30/30/30; hangi sekansların gizlendiği eşit olasılıkla |
| Açık sekansın μ kanalı | O sekansın gerçek bölgesel ortalaması, σ = 0 |
| Model | Düz 3B U-Net, 5 seviye, 24 tabanlı (24-48-96-192-384). Attention U-Net kullanılmıyor (27 Kasım): soru mimari değil, μ/σ'nın katkısı |
| Normalleştirme | Instance norm + LeakyReLU(0,01). Yığın 2 olduğu için BatchNorm yok |
| Derin denetim | Çözücünün 4 seviyesinde kayıp, ağırlık 1/2ᵏ (toplamı 1). Hedef alt seviyelere ortalama havuzlamayla küçültülür |
| Test zamanı artırma | 3 eksende ayna, 8 birleşimin olasılık ortalaması. Yalnız çıkarımda |
| ET son işlemi | Tahmin edilen ET T vokselden azsa ET silinir (nekroza döner). T her model için doğrulamada aynı yöntemle seçilir |
| Özgün ızgarada Dice | Test tahmini 128³'ten 240×240×155'e geri örneklenir; Dice orada da raporlanır |
| Artık kodlayıcı | Kapalı; süre kalırsa açılabilir (`artik` ayarı) |

## Kurgu

- Çıktı: WT, TC, ET (çok etiketli sigmoid). Kayıp Dice + BCE.
- Girdi 128³ (Aşama 1 önbelleği), kırpma yok. Kanallar:
  - 4 görüntü (gizli sekans sıfır);
  - 4 erişilebilirlik;
  - B+μ'de 4 μ;
  - B+μ+σ'da ayrıca 4 σ.
- μ/σ, Aşama 1'in 4×4×4 alt bölge ızgarasından 128³'e büyütülür.
- μ/σ 32³'ten 128³'e en yakın komşuyla büyütülür (her 4×4×4 küp aynı değeri alır; bölgesel ortalamanın tanımı korunur). Geçersiz hücrelerde μ = σ = 0.
- Doğrulama ve testte iki modelin karışımı: μ̄ = (μ_A + μ_B)/2, σ̄² = (σ_A² + σ_B²)/2 + ((μ_A − μ_B)/2)².
- Gizleme ve μ/σ bırakma, (tohum, epoch, çekim) ile belirlenir; üç model aynı sırayı görür.
- Eğitim tarifi nnU-Net'ten, arama yapılmadan sabit: SGD (Nesterov, momentum 0,99), öğrenme oranı 0,01 ve poly azalma (1 − adım/toplam)^0,9, ağırlık azaltma 3·10⁻⁵, gradyan kırpma 12, AMP, yığın 2.
- En fazla 80 epoch, sabır 10, en az 20 epoch. Seçim ölçütü: doğrulamada çekim başına sabit bir görünümde WT/TC/ET Dice ortalaması (TTA ve son işlem yok).
- Aşırı uyum: aynı ölçüm sabit 64 eğitim çekiminde de alınır; fark epoch başına `epochlar.csv`'ye yazılır.
- Artırma (GPU'da, yığın düzeyinde): 3 eksende ayna (her biri p=0,5); p=0,3 ile ±15° döndürme ve ±%15 ölçek; açık sekanslarda yoğunluk a·x + b (a ∈ [0,9; 1,1], b ∈ [−0,1; 0,1]), aynı dönüşüm açık sekansın μ'süne de uygulanır. Uzaysal dönüşüm görüntü, μ, σ ve hedefe tek ızgarayla uygulanır.
- Doğrulama ve test: her çekim 15 açık sekans alt kümesinin hepsinde ölçülür.

## Aşırı uyum ve sızıntı önlemleri

1. **Çapraz üretim:**
   - Eğitim hastalarının μ/σ'sı karşı yarının modelinden gelir: A ← F-B, B ← F-A.
   - Doğrulama ve test için F-A ile F-B'nin ortalaması kullanılır. Ortalama, tek modelden biraz daha iyi olabilir; bu fark raporda belirtilir.
2. **Tahmin bırakma:** Eğitimde μ/σ kanalları %20 olasılıkla sıfırlanır.
   - Bırakılan (ya da geçersiz hücredeki) μ'yü "beyin ortalaması" demek olan μ = 0'dan ayırmak için iki μ modeline sekans başına bir **μ geçerlilik kanalı** eklenir: B-mu 16, B-mu-sigma 20 kanal. Bu kanal olmasaydı B-mu-sigma bırakmayı σ = 0'dan anlayabilir, B-mu anlayamazdı; σ karşılaştırması kirlenirdi.
3. **Artırma:** Ayna, küçük döndürme ve ölçek, yoğunluk kayması. Uzaysal dönüşüm μ/σ haritalarına ve maskeye de aynen uygulanır; bunun için ayrı bir sınama yazılır.
4. **Erken durma:** Doğrulamada ortalama Dice'a göre. Test bölmesi yalnız en sonda bir kez kullanılır.
5. **Aşırı uyum ölçümü:** Eğitim ve doğrulama Dice farkı epoch başına kaydedilir.

## Dosyalar (27 Kasım)

| Dosya | İçerik |
|---|---|
| `asama2_paket.py` | Aşama 1 → Aşama 2 çıktı paketi, sızıntı denetimleri P1–P5 |
| `asama2_veri.py` | Paket okuma, karışım, gizleme, kanal kurma, artırma, Dice, sızıntı testleri S1–S7 |
| `asama2_model.py` | 3B U-Net (IN + LeakyReLU, derin denetim, isteğe bağlı artık blok), Dice + BCE kaybı |
| `asama2_egitim.py` | Eğitim döngüsü, erken durma, `son.pt`/`en_iyi.pt`, SIGTERM'de kayıt ve sürdürme |
| `asama2_degerlendirme.py` | 15 alt küme, TTA, bölge eşikleri ve ET eşiği, önyükleme + Holm, μ karıştırma, kâhin/σ ablasyonu, doz–yanıt, kilitli test (özgün ızgarada Dice ve HD95) |
| `kaggle_asama2.py` | Kaggle koşucusu (2×T4, GPU başına kuyruk, oturumlar arası sürdürme) |

## Kodun parçaları (yazım sırası)

1. **Çıktı paketi (Aşama 1 tarafı):** Çekim ve koşul başına μ, σ, kaynak model ve hasta yarısı.
2. **Veri yükleyici ve gizleme;** sızıntı testleri:
   - gizli kanal sıfır mı;
   - eğitim hastasının tahmini karşı yarıdan mı geliyor;
   - bölmeler ayrık mı.
3. **Model:** Girdi kanalları ayarla seçilir.
4. **Eğitim döngüsü:** AMP, kosinüs öğrenme oranı, erken durma, `son.pt`/`en_iyi.pt`, Kaggle kosucusuyla oturumlar arası sürdürme.
5. **Değerlendirme:**
   - 15 alt kümede WT/TC/ET Dice'ı (HD95 isteğe bağlı);
   - modeller arası eşleştirilmiş önyükleme güven aralığı;
   - μ'yü hastalar arasında karıştırma testi.
6. **Test tahmini:** Yerelde, çünkü test hacimleri Kaggle önbelleğinde yok.

## Hesaplama

- 24 taban, 16 tabana göre epoch başına ~1,5 kat sürer.
- Üç model iki T4'te ~13–15 saat sürer (tahmin). Gerçek hız, kısa bir hız sınamasıyla ölçülecek.
- Kaggle kotası 28 Kasım 03:00'te 30 saate yenilenir.

## Çalıştırma sırası

1. **Paket (yerel, F-A/F-B son ağırlıkları gelince ve F-T bitince):**
   `python asama2_paket.py --fa <F-A/en_iyi.pt> --fb <F-B/en_iyi.pt>` → `sonuclar/asama2-paket/` (~7,2 GB).
   Kaggle için: `tar -cf asama2-paket.paket -C sonuclar asama2-paket` → veri seti `brats-asama2-paket`.
2. **Eğitim (Kaggle, `kaggle_asama2.py`):** `gorev.json` örneği:
   ```json
   {"isler": [
     {"ad": "B",          "komut": ["asama2_egitim.py", "--model", "B",          "--paket", "{PAKET}", "--cikti", "{SONUC}/B"]},
     {"ad": "B-mu",       "komut": ["asama2_egitim.py", "--model", "B-mu",       "--paket", "{PAKET}", "--cikti", "{SONUC}/B-mu"]},
     {"ad": "B-mu-sigma", "komut": ["asama2_egitim.py", "--model", "B-mu-sigma", "--paket", "{PAKET}", "--cikti", "{SONUC}/B-mu-sigma"]}],
    "sure_saat": 11.25}
   ```
   Oturum dolarsa sonraki çekirdek `kernel_sources` ile sürdürür.
3. **Doğrulama değerlendirmesi:** `asama2_degerlendirme.py dogrulama` (TTA 8), gerekirse `--kaynak F-A`; sonra `esik`, `karsilastir`, `karistir`, `ablasyon`, `doz`.
4. **Kilitli test (yerel, bir kez):** `asama2_degerlendirme.py test`.

## Duman sınaması (27 Kasım, CPU, bölüm başına 2 çekim, 4 tabanlı küçük ağ)

- Sızıntı testleri S1–S6 geçti. S3 ilk denemede testin kendi hatasını yakaladı (beklenen μ'de hedef sırası), düzeltildi.
- Sürdürme: 4. epoch'un 1. adımında SIGTERM ile kesilip sürdürülen koşu, kesintisiz koşuyla 4 epoch boyunca doğrulama/eğitim Dice'ı ve öğrenme oranında bit düzeyinde aynı.
- Değerlendirme zinciri (dogrulama → esik → karsilastir → karistir → test) uçtan uca çalıştı. Test yolu, kilidi açmadan doğrulama çekimleriyle sınandı.
- **Çözünürlük tavanı:** gerçek etiketin 128³ hali özgün ızgaraya geri örneklenince Dice WT 0,97 / TC 0,96 / ET 0,93. 128³ vokseli 1,9 mm kenarlı (6,84 mm³); ET'nin ince halkası bu ızgarada kayıp veriyor. Raporda belirtilecek.
- μ geçerlilik kanalı eklendikten sonra (27 Kasım) iki μ modeli ve değerlendirme zinciri yeniden koşuldu; S3 kanalın paketteki geçerli maskesine eşit olduğunu ve bırakmada sıfırlandığını denetliyor. Yükleyici işçileri açıkça fork ile başlıyor: Python 3.14'te varsayılan forkserver, Aşama 1 ortamını pickle edemiyor.
- 24 tabanlı gerçek model 12,71 M parametre. GPU'da adım süresi ve Kaggle koşucusu henüz sınanmadı; ilk Kaggle oturumunun ilk epoch'u hızı ölçer.

## Hiperparametreler ve değerlendirme eklemeleri (27 Kasım)

**Eğitim ayarları donduruldu.** B-mu-sigma bu ayarlarla başladı. Bir ayar ancak üç model birden yeniden eğitilirse
adilce değişebilir. Bu yüzden değişiklik yalnız pilot kuralıyla yapılır: tek etken, en fazla 2 tur.

| Pilotta görülen | Değişecek tek ayar |
|---|---|
| Az öğrenme (eğitim ≈ doğrulama, ikisi de düşük) | Taban 24 → 32 (önce 4050'de bellek ölçülür) |
| Aşırı uyum (eğitim − doğrulama > 0,05) | Uzaysal artırma olasılığı 0,3 → 0,5 ve gamma artırması |
| Kararsızlık ya da NaN | Öğrenme oranı 0,01 → 0,005 |

**Eğitimden sonra doğrulamada seçilenler.** Her model için aynı yöntem kullanılır ve test görülmez. Hepsi tek bir
doğrulama geçişinde ölçülür (`dogrulama` → `esik`):

- τ_WT ve τ_TC, ızgara {0,3; 0,4; 0,5; 0,6; 0,7} üzerinde ayrı ayrı seçilir.
- (τ_ET, T) birlikte seçilir. T, ET'nin silindiği en küçük voksel sayısı.
- Izgara Dice'ı iç içe değildir (p_k > τ). Testte seçilen τ iç içe uygulanır (ET ⊆ TC ⊆ WT).
- Testte 0,5 eşiğindeki Dice de yazılır; eşik ayarının ne kazandırdığı görülsün.

**Değerlendirme eklemeleri:**

- **Holm düzeltmesi:** Her (grup, ölçü) içindeki üç karşılaştırmaya uygulanır. Birincil sonuç "hepsi/ort"; alt
  kümeler keşif amaçlıdır.
- **HD95:** Yalnız testte, özgün ızgarada (mm). Kesin Öklid uzaklık dönüşümüyle, T ∪ G'nin sınır kutusunda
  hesaplanır. Yalnız biri boşsa 373,13 alınır (BraTS kuralı).
- **`ablasyon`:**
  - kâhin: gizli μ yerine gerçek bölgesel ortalama, σ = 0. Bu, Aşama 1 kusursuz olsaydı ulaşılacak tavanı verir.
  - σ = 0: yalnız B-mu-sigma için; model σ'yı kullanıyor mu sorusunu yanıtlar.
  - 14 gizli görünüm, TTA 1.
- **`doz`:**
  - Aşama 1'in görünüm hatası: e = ort |μ̄ − μ|. Burada μ̄ karışık tahmin, μ gerçek bölgesel ortalama.
  - Kazanç: Δ = Dice(B-mu) − Dice(B).
  - ρ(e, Δ): aynı gizleme içinde Spearman korelasyonu. Güven aralığı hasta önyüklemesiyle. Beklenen ρ < 0.
- **Negatif kontrol:** `gizli=0` grubunda B-mu − B ≈ 0 çıkmalı.

**Tohum varyansı:** B, 43 tohumuyla bir kez daha eğitilir (arkadaşın 4050'si B-mu-sigma'dan sonra boşalınca).
δ = |B₄₂ − B₄₃|. |B-mu − B| < δ ise "μ katkı sağladı" denmez.

**Eğitim ve test girdisi kayması ölçüldü** (pakette 60'ar çekim, z-birimi):

| Kaynak | σ ortalaması | \|μ − gerçek\| |
|---|---|---|
| Eğitim, tek model | 0,556 | 0,451 |
| Doğrulama, tek model | 0,550–0,576 | 0,438–0,447 |
| Doğrulama, karışım | 0,578 | 0,433 |

- Karışımda σ yalnız %4 büyük; eğitim değiştirilmedi.
- Gauss hatasında E|e| = σ√(2/π), yani σ/|e| ≈ 1,25 beklenir. Ölçülen oran eğitimde 1,23, karışımda 1,33.
