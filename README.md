# BraTS 2023: eksik MR sekanslarıyla tümör segmentasyonu

Ders projesi (Yapay Sinir Ağları). İki aşama:

1. **Aşama 1:** Açık sekanslardan gizli sekansların bölgesel ortalamasını (μ) ve belirsizliğini (σ) tahmin eden
   transformer (`codebase/A-asama1.ipynb`).
2. **Aşama 2:** Düz bir 3B U-Net ile segmentasyon; üç model aynı ayarla karşılaştırılır: B (yalnız açık sekanslar),
   B-mu (+ μ), B-mu-sigma (+ μ ve σ).
3. **Aşama 3:** Aşama 1 net katkı sağlamadı. Yerine her sekans için ayrı bir uzman (U1–U4) eğitiliyor. Ardından
   uzmanların kodlayıcıları ve B, tek bir hibrit modelde birleştiriliyor (`asama3-plani.md`).

Soru: Aşama 1'in tahmini, eksik sekanslı segmentasyona net katkı sağlıyor mu? (Cevap: hayır; bkz. `asama3-plani.md` §1.)

**Sonuç (doğrulama, 15 kombinasyon, TTA-8):** U-Hibrit-B 78.8 Dice (genel model B-devam 76.2; +2.7 [+2.3, +3.1]),
15 kombinasyonun hepsinde önde. Ayrıntılar: `asama3-plani.md` §5 ve `final-rapor/`.

## Dosyalar

| Yol | İçerik |
|---|---|
| `asama1-final-plani.md`, `asama2-plani.md` | Kararlar, sızıntı önlemleri, hiperparametre planı |
| `codebase/A-asama1.ipynb` | Aşama 1 defteri (veri, model, eğitim, ölçüm) |
| `codebase/asama2_paket.py` | Aşama 1 tahminlerini çapraz üretimle çekim başına paketler |
| `codebase/asama2_veri.py` | Kanal kurulumu, gizleme, artırma, Dice, sızıntı testleri |
| `codebase/asama2_model.py`, `asama2_egitim.py` | 3B U-Net ve sürdürülebilir eğitim |
| `codebase/asama2_degerlendirme.py` | Doğrulama, eşik seçimi, karşılaştırma, ablasyonlar, kilitli test |
| `codebase/kaggle_asama2.py` | Kaggle ve yerel GPU koşucusu |
| `codebase/KURULUM.md` | Yerel GPU'da kurulum ve çalıştırma |
| `asama3-plani.md` | Aşama 3 planı, uzman sonuçları ve sonraki adımlar |
| `asama3-hibrit-tasarim.md`, `asama3-t1-uzman-plani.md` | Hibrit tasarımı (literatür, kayıp) ve ilk uzmanın planı |
| `codebase/asama3_uzman.py`, `asama3_hibrit.py` | Sekans uzmanları ve hibrit model |
| `codebase/kaggle-hibrit/` | Hibrit için Kaggle koşucusu ve görev dosyası |
| `codebase/asama3_olc15.py` | 15 kombinasyon ölçümü (TTA-8, yönlendirme, önyükleme); `--bolum test` ile kilitli test |
| `codebase/asama3_bilgi_matrisi.py` | Ek deney: eldeki sekanslardan eksik sekansın uzman özelliklerini attention ile tahmin (28 çift) |
| `TEST.md` | Kilitli testi çalıştırma talimatı; ağırlıklar GitHub Releases'ta (`agirliklar-v1`) |
| `codebase/AnnBRATs-final.ipynb` | **Final defteri:** bütün sonuçları kayıtlı tablolardan yeniden üretir; final modelle örnek çıkarım (çıktılarıyla kayıtlı) |
| `final-rapor/` | Final raporu (Word) ve onu üreten betikler (`veri_ve_sekiller.py` → `rapor.js`) |
| `literatur-karsilastirma.md` | Aynı veri setindeki yöntemlerle karşılaştırma ve koşul farkları |
| `codebase/sonuclar/asama2/`, `codebase/sonuclar/asama3/` | Ölçüm tabloları ve eğitim geçmişleri (ağırlıklar Releases'ta) |
| `codebase/sonuclar/asama1-v4/tam/` | Aşama 1 tam koşularının sonuçları ve ağırlıkları |

## Veri

BraTS 2023 verisi lisansı gereği bu repoda yoktur. Önbellek ve Aşama 2 paketi özel Kaggle veri setlerindedir;
erişim için proje sahibine yazın.
