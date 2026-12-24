// Final raporu (Word). Sayılar veriler.json'dan, şekiller sekil-*.png'den okunur.
// node final-rapor/rapor.js  →  final-rapor/AnnBRATs-final-raporu.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType, HeadingLevel,
  WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber, TableOfContents,
} = require("docx");

const D = __dirname;
const V = JSON.parse(fs.readFileSync(path.join(D, "veriler.json"), "utf8"));
const O = V.olcum15;
const HB = O["U-Hibrit-B"] ? "U-Hibrit-B" : "U-Hibrit"; // ana model
const YON = O["Yönlendirme[U-Hibrit-B]"] ? "Yönlendirme[U-Hibrit-B]" : "Yönlendirme[U-Hibrit]";
const SEK = ["t1n", "t1c", "t2w", "t2f"];
const SEK_AD = { t1n: "T1", t1c: "T1c", t2w: "T2", t2f: "FLAIR" };

// ---------- yardımcılar ----------
const yuz = (x, d = 1) => (x * 100).toFixed(d).replace(".", ",");
const sayi = (x, d = 3) => Number(x).toFixed(d).replace(".", ",");
const isaretli = (x, d = 1) => (x >= 0 ? "+" : "−") + yuz(Math.abs(x), d);
const ga = (f) => (f.ga ? `${isaretli(f.fark)} [${isaretli(f.ga[0])}; ${isaretli(f.ga[1])}]` : `${isaretli(+f.fark)} [${isaretli(+f.alt95)}; ${isaretli(+f.ust95)}]`);
const acikAd = (k) => SEK.filter((_, i) => k[i] === "1").map((s) => SEK_AD[s]).join(" + ");

const FONT = "Calibri";
const IC_GEN = 9026; // A4, 1" kenar boşluğu → DXA

function p(metin, ek = {}) {
  const parcalar = Array.isArray(metin) ? metin : [metin];
  return new Paragraph({
    spacing: { after: 120, line: 276 },
    alignment: ek.hiza || AlignmentType.JUSTIFIED,
    ...ek.par,
    children: parcalar.map((t) => (typeof t === "string" ? new TextRun(t) : new TextRun(t))),
  });
}
const k = (text) => ({ text, bold: true });
const i = (text) => ({ text, italics: true });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const madde = (metin, seviye = 0) =>
  new Paragraph({
    numbering: { reference: "madde", level: seviye },
    spacing: { after: 60, line: 264 },
    children: (Array.isArray(metin) ? metin : [metin]).map((t) => new TextRun(t)),
  });
let sekilNo = 0;
let tabloNo = 0;
const altyazi = (t0) => {
  const t = t0.replace(/^Şekil \d+\./, () => `Şekil ${++sekilNo}.`);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 60, after: 200 },
    children: [new TextRun({ text: t, italics: true, size: 18, color: "52514E" })],
  });
};

function sekil(ad, genislikCm, oran) {
  const veri = fs.readFileSync(path.join(D, ad));
  const w = Math.round(genislikCm * 37.8);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 0 },
    keepNext: true,
    children: [new ImageRun({ type: "png", data: veri, transformation: { width: w, height: Math.round(w * oran) } })],
  });
}
function pngOran(ad) {
  const b = fs.readFileSync(path.join(D, ad));
  return b.readUInt32BE(20) / b.readUInt32BE(16);
}

const KENAR = { style: BorderStyle.SINGLE, size: 4, color: "BFBEB8" };
function tablo(basliklar, satirlar, oranlar, ek = {}) {
  const top = oranlar.reduce((a, b) => a + b, 0);
  const gen = oranlar.map((o) => Math.floor((o / top) * IC_GEN));
  gen[gen.length - 1] += IC_GEN - gen.reduce((a, b) => a + b, 0);
  const hucre = (t, j, baslik, vurgu) =>
    new TableCell({
      width: { size: gen[j], type: WidthType.DXA },
      shading: baslik ? { fill: "EDECE8", type: ShadingType.CLEAR, color: "auto" } : vurgu ? { fill: "EAF2FB", type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      borders: { top: KENAR, bottom: KENAR, left: KENAR, right: KENAR },
      children: [
        new Paragraph({
          alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: String(t), bold: baslik || (vurgu && j === 0), size: 18 })],
        }),
      ],
    });
  const vurgulu = ek.vurgu || (() => false);
  return new Table({
    width: { size: IC_GEN, type: WidthType.DXA },
    columnWidths: gen,
    rows: [
      new TableRow({ tableHeader: true, children: basliklar.map((t, j) => hucre(t, j, true)) }),
      ...satirlar.map((s, r) => new TableRow({ cantSplit: true, children: s.map((t, j) => hucre(t, j, false, vurgulu(s, r))) })),
    ],
  });
}
const tabloBasligi = (t0) => {
  const t = t0.replace(/^Tablo \d+\./, () => `Tablo ${++tabloNo}.`);
  return new Paragraph({ keepNext: true, spacing: { before: 200, after: 80 }, children: [new TextRun({ text: t, bold: true, size: 20 })] });
};

// ---------- sayılar ----------
const a1 = V.asama1_genel;
const t1cSatir = (acik, bolge) => V.asama1_t1c.find((r) => r.acik === acik && r.bolge === bolge);
const a2 = V.asama2;
const abl = (m, ko, o) => V.asama2_ablasyon.find((r) => r.model === m && r.kosul === ko && r.olcu === o);
const doz = V.asama2_doz;
const uz = V.uzmanlar;
const uzAnahtar = (s, onek) => Object.keys(uz[s]).find((x) => x.startsWith(onek));
const eg = V.egriler;
const hb = O[HB];
const bd = O["B-devam"];
const uh = O["U-Hibrit"];
// Kilitli test (188 çekim, bir kez). y_ = özgün 240 × 240 × 155 ızgarada Dice; yoksa test bölümleri atlanır.
const T = V.test15;
const tY = (m, gr = "hepsi") => T[m][gr].y_ort;
const tFark = (m, gr = "hepsi") => T[m][gr].fark_y_ort;
const tUstun = T ? ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011", "1110", "1101", "1011", "0111", "1111"]
  .filter((kd) => T[HB]["acik" + kd].y_ort > T["B-devam"]["acik" + kd].y_ort).length : 0;
const tIzgaraFarki = T ? Math.max(...["B-devam", HB].map((m) => Math.abs(T[m].hepsi.ort - T[m].hepsi.y_ort))) : 0;

// ---------- içerik ----------
const govde = [];

// Kapak
govde.push(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Yapay Sinir Ağları · Dönem Projesi", size: 24, color: "52514E" })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun("Eksik MR Sekanslarıyla Beyin Tümörü Segmentasyonu")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [new TextRun({ text: "Sekanslar arası tahminden sekans uzmanlarına ve hibrit modele (BraTS 2023 GLI)", size: 26, color: "52514E" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Final raporu", bold: true, size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Hazırlayanlar: ……………………………………", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Aralık 2026", size: 22 })] }),
  new Paragraph({ children: [new PageBreak()] }),
);

// Özet
govde.push(
  h1("Özet"),
  p([
    "Klinik MR çekimlerinde dört standart sekansın (T1, kontrastlı T1 = T1c, T2, FLAIR) biri ya da birkaçı sıklıkla eksiktir. Bu projede BraTS 2023 yetişkin glioma verisinde (1 251 çekim, 1 133 hasta), sekansların ",
    k("herhangi bir alt kümesiyle"),
    " çalışan bir tümör segmentasyon modeli geliştirdik ve 15 açık sekans kombinasyonunun hepsinde ölçtük. Çalışma üç aşamada ilerledi. ",
    k("Aşama 1'de"),
    " açık sekanslardan gizli sekansın bölgesel yoğunluğunu ve belirsizliğini tahmin eden bir Transformer eğittik; model 28 koşulun 28'inde konum atlasını geçti ve %90 tahmin aralıkları bütün beyinde nominal kapsamaya ulaştı. ",
    k("Aşama 2'de"),
    ` bu tahminleri 3B U-Net'e ek kanal olarak verdik. Önceden kayıt altına alınan karşılaştırmada tahmin kanalları segmentasyonu iyileştirmedi, tersine ${yuz(-V.asama2_fark[0].fark)} puan düşürdü. Kâhin ablasyonu, Aşama 1 kusursuz olsa bile kazancın sınırlı kalacağını gösterdi. `,
    k("Aşama 3'te"),
    " yaklaşımı değiştirdik: her sekans için ayrı bir uzman ağ eğittik ve bu uzmanların kodlayıcılarını, genel modelin kodlayıcısı ve çözücüsüyle tek bir hibrit modelde birleştirdik. ",
    `Uzmanlar tek sekans durumunda genel modeli dört sekansın dördünde de 3–5 puan geçti (hepsinde p < 0,0001). Hibrit model (${HB}), 15 kombinasyon ortalamasında Dice'ı genel modele göre ${ga(hb.hepsi.fark_ort)} puan artırdı (%95 GA; ${yuz(bd.hepsi.ort)} → ${yuz(hb.hepsi.ort)}). `,
    `Tek sekansta uzmanı kullanan yönlendirme kuralıyla ortalama ${yuz(O[YON].hepsi.ort)} oldu. `,
    T ? `Model seçimi bittikten sonra bir kez ölçülen kilitli test bölmesinde (188 çekim, özgün 240 × 240 × 155 ızgara) kazanç korundu: ${yuz(tY("B-devam"))} → ${yuz(tY(HB))}, fark ${ga(tFark(HB))} puan; ${HB} 15 kombinasyonun ${tUstun}'inde tabandan yüksek. ` : "",
    `Ek bir deneyde eksik sekansın segmentasyon özelliklerinin eldeki sekanslardan büyük ölçüde (tümörde R² ≈ 0,7) tahmin edilebildiğini, ama bu tahminin segmentasyona yeni bilgi katmadığını gösterdik. Sonuçlarımız 1,9 mm çözünürlükte ve sınırlı hesapla elde edildi; aynı veri setindeki güncel yöntemlerin (1 mm, 200–1 700 epoch) ortalamasının yaklaşık ${Math.round(83.3 - O[YON].hepsi.ort * 100)} puan altında, RFNet ve mmFormer'ın ise biraz üzerindedir.`,
  ]),
  p([k("Anahtar kelimeler: "), "beyin tümörü segmentasyonu, eksik modalite, BraTS 2023, 3B U-Net, Transformer, sekans uzmanları, hibrit füzyon"]),
  new Paragraph({ children: [new PageBreak()] }),
  h1("İçindekiler"),
  new TableOfContents("İçindekiler", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1. Giriş
govde.push(
  h1("1. Giriş"),
  p("Glioma segmentasyonunda dört MR sekansı birbirini tamamlar. FLAIR ve T2 ödemi (tümörün tamamı, WT) iyi gösterir. T1c kontrast tutan tümörü (ET) ve tümör çekirdeğini (TC) belirgin kılar. T1 ise anatomik referanstır. Gerçek klinik koşulda bu sekansların biri ya da birkaçı; protokol farkı, hasta hareketi, kontrast madde kullanılamaması ya da süre baskısı nedeniyle eksik olabilir. Dört sekansla eğitilmiş bir modele eksik sekans verildiğinde başarım keskin biçimde düşer."),
  p([
    "Projenin çıkış noktası Zhou ve arkadaşlarının (2020) çalışmasıdır. BraTS 2018'de yalnız T1c gizliyken ET Dice'ı %12,9'a, dört sekans açıkken %69,1'e ulaşmışlardı; 15 kombinasyon ortalamaları WT/TC/ET için 59,7 / 48,3 / 37,6 idi. Bu fark, eksik sekansın bilgisinin başka sekanslardan ne ölçüde geri kazanılabileceği sorusunu doğurdu. Projenin ilk araştırma sorusu şuydu: ",
    i("açık sekanslardan gizli sekansın bölgesel sinyali ve bu tahminin belirsizliği öğrenilebilir mi, ve bu bilgi segmentasyona net katkı sağlar mı?"),
  ]),
  p("Bu soruya ilk iki aşamada önceden sabitlenmiş ölçütlerle yanıt verdik. Yanıt olumsuz çıkınca, literatürde son yıllarda öne çıkan yaklaşıma, yani sekans başına ayrı kodlayıcı ve maskeli füzyona yöneldik. Ancak sıfırdan eğitmek yerine, önce her sekans için tek başına çalışan bir uzman eğittik ve hibrit modeli bu uzmanlardan başlattık."),
  p("Raporun katkıları şunlardır:"),
  madde("Eksik sekans için bölgesel yoğunluk ve belirsizlik tahmini yapan, kalibrasyonu ölçülmüş bir Transformer (Aşama 1)."),
  madde("Bu tahminlerin segmentasyona katkısının önceden kayıtlı, eşleştirilmiş, Holm düzeltmeli bir karşılaştırmayla sınanması; kâhin ablasyonu ve doz–yanıt analiziyle olumsuz sonucun nedenlerinin incelenmesi (Aşama 2)."),
  madde("Dört sekans uzmanı ve bunları genel modelle birleştiren hibrit model; 15 kombinasyonun tamamında test zamanı artırmalı (TTA) ve hasta düzeyinde önyüklemeli ölçüm (Aşama 3)."),
  madde("Eksik sekansın segmentasyon özelliklerinin eldeki her sekans kümesinden ne ölçüde tahmin edilebildiğini ve bu tahminin segmentasyona katkısını ölçen bir bilgi matrisi (ek deney)."),
  madde("Aynı veri setinde çalışan güncel yöntemlerle, protokol farklarını açıkça belirten bir karşılaştırma."),
);

// 2. Veri ve deney düzeni
govde.push(
  h1("2. Veri ve deney düzeni"),
  h2("2.1 Veri ve bölme"),
  p("BraTS 2023 Adult Glioma (GLI) eğitim paketindeki 1 251 çekimin tamamını kullandık. Her çekimde dört sekans ve uzman segmentasyonu vardır (etiketler: 1 nekroz, 2 ödem, 3 kontrast tutan tümör). Değerlendirilen bölgeler BraTS tanımına uyar: WT = {1, 2, 3}, TC = {1, 3}, ET = {3}. İki kez çekilmiş 118 hastanın bütün çekimleri aynı grupta tutularak hasta düzeyinde bölme yapıldı (tohum 42):"),
  tabloBasligi("Tablo 1. Hasta düzeyinde veri bölmesi"),
  tablo(["Bölüm", "Hasta", "Çekim", "ET içeren hasta"], [
    ["Eğitim", "793", "878", "772"], ["Doğrulama", "170", "185", "168"], ["Test (kilitli)", "170", "188", "164"],
  ], [3, 2, 2, 2]),
  p(""),
  T
    ? p("Test bölmesi model geliştirme boyunca hiç açılmadı. Bütün seçimler (epoch, eşik, yönlendirme kuralı) doğrulamada yapıldı ve §5.6 dışındaki bütün sayılar doğrulama bölmesindedir. Test bölmesi en sonda, seçilmiş modellerle bir kez ölçüldü (§5.6).")
    : p("Test bölmesi proje boyunca hiç açılmadı. Bütün model seçimleri ve bu rapordaki sayılar doğrulama bölmesindedir. En iyi epoch da doğrulamada seçildiği için sayılar bir miktar iyimserdir (bkz. §7)."),
  h2("2.2 Önişleme"),
  p("Her sekans kendi beyin içi vokselleriyle z-puanına normalize edildi. Bütün eğitim çekimlerinin beyin kutularından türetilen 243 mm'lik ortak bir küp 128³ ızgaraya örneklendi; voksel kenarı yaklaşık 1,9 mm'dir. Etiketler en yakın komşu ile örneklendi. Bu ızgaranın bir bedeli vardır: gerçek etiketin 128³ hali özgün ızgaraya geri örneklendiğinde Dice WT 0,97 / TC 0,96 / ET 0,93'te kalır. ET'nin ince halkası 1–2 voksele düşer; tek voksellik aşındırmada ET hacminin medyan olarak yalnız %7'si kalır."),
  h2("2.3 Gizleme ve değerlendirme protokolü"),
  p("Eğitimde her örnekte gizlenen sekans sayısı k = 0, 1, 2, 3 için %10, %30, %30, %30 olasılıkla seçildi; hangi sekansların gizleneceği eşit olasılıklıdır. Gizli sekansın görüntü kanalı sıfırlanır ve ayrı bir erişim kanalı (0/1) modele hangi sekansın eksik olduğunu bildirir. Gizleme dizisi (tohum, epoch, çekim) üçlüsünden belirlenir; böylece karşılaştırılan modeller aynı diziyi görür."),
  p("Değerlendirmede her doğrulama çekimi 15 boş olmayan sekans alt kümesinin her birinde ayrı ayrı ölçülür. Çıkarımda üç eksende aynalamanın 8 birleşiminin olasılık ortalaması alınır (TTA-8). Dice önce çekim başına, sonra hasta başına ortalanır (170 hasta). Modeller arası farklar hasta düzeyinde eşleştirilmiş önyüklemeyle (10 000 örnek) %95 güven aralığı (GA) ve iki yönlü p ile verilir. Birincil ölçü 15 kombinasyonun ve üç bölgenin ortalamasıdır."),
);

// 3. Aşama 1
const t1cTum = t1cSatir("T1+T2+FLAIR", "Beyin");
const t1cET = t1cSatir("T1+T2+FLAIR", "ET");
govde.push(
  h1("3. Aşama 1: Sekanslar arası tahmin"),
  h2("3.1 Yöntem"),
  p("Aşama 1, uzman etiketi kullanmadan (özdenetimli) bir hedef sekansın görüntüsünü saklayıp diğer açık sekanslardan bu sekansın bölgesel yoğunluğunu tahmin eder. 128³ hacim 8³ = 512 yamaya (16³ voksel), her yama da 4³ voksellik 64 alt bölgeye ayrılır; tahmin birimi 32³ ızgaradaki alt bölge ortalamasıdır."),
  madde("Her açık sekansın her yaması küçük bir 3B CNN ile 256 boyutlu bir tokena dönüştürülür; konum ve sekans gömmesi eklenir."),
  madde("Açık sekansların tokenları iki Transformer katmanında birbirini görür (anahtar ve değerler)."),
  madde("Her gizli sekans için her yamada bir sorgu tokenı, iki çapraz dikkat bloğuyla açık tokenlardan bilgi toplar."),
  madde("Doğrusal bir başlık her alt bölge için ortalama μ ve log-varyans s üretir; σ = e^(s/2)."),
  p("Kayıp, ağırlıksız Gauss negatif log-olabilirliği (σ'nın kalibrasyonu için) ile tümörü ağırlıklandıran bir ortalama mutlak hata teriminin toplamıdır (yalnız μ'ye etki eder). Hiperparametreler 12 denemelik rastgele aramayla küçük bir alt kümede seçildi; tam model bütün eğitim hastalarında 40 epoch'a kadar eğitildi. Aşama 2'de sızıntıyı önlemek için eğitim hastaları iki yarıya bölündü ve her yarının tahmini diğer yarıda eğitilmiş modelden üretildi (çapraz üretim)."),
  h2("3.2 Sonuçlar"),
  p(`Ölçümler 185 doğrulama çekiminde, 28 (hedef, açık küme) koşulunun hepsindedir. Model bütün beyinde ortalama MAE ${sayi(a1.Beyin.mae)} (z birimi) ile ${a1.Beyin.atlasi_gecen}/28 koşulda konuma özgü eğitim atlasını ve ${a1.Beyin.kopyayi_gecen}/28 koşulda en benzer açık sekansı kopyalamayı geçti. ET bölgesinde atlası ${a1.ET.atlasi_gecen}/28, kopyayı ${a1.ET.kopyayi_gecen}/28 koşulda geçti. %90 tahmin aralığının kapsaması bütün beyinde ortalama %${yuz(a1.Beyin.kapsama90)} (nominal %90), ET'de ise %${yuz(a1.ET.kapsama90)} oldu: belirsizlik normal dokuda iyi kalibre, tümörde ise fazla iyimserdir.`),
  tabloBasligi("Tablo 2. Birincil koşul: T1c gizli, T1 + T2 + FLAIR açık (MAE, z birimi; düşük daha iyi)"),
  tablo(["Bölge", "Model", "Sıfır tahmini", "Kopya", "Atlas", "Kapsama90"], [
    ["Bütün beyin", sayi(t1cTum.mae), sayi(t1cTum.mae_sifir), sayi(t1cTum.mae_kopya), sayi(t1cTum.mae_atlas), "%" + yuz(t1cTum.kapsama90)],
    ["ET", sayi(t1cET.mae), sayi(t1cET.mae_sifir), sayi(t1cET.mae_kopya), sayi(t1cET.mae_atlas), "%" + yuz(t1cET.kapsama90)],
  ], [3, 2, 2, 2, 2, 2]),
  p(""),
  p("Birincil koşulda ET MAE'si önceden belirlenen 1,40 kabul sınırının belirgin biçimde altındadır. Ancak T1c'nin ET'deki asıl bilgisi, yani kontrast tutan halkanın parlaklığı, açık sekanslarda fiziksel olarak bulunmaz. Model ET'de parlaklığı ortalamaya doğru büzer; kapsamanın %67'de kalması bunu gösterir. Bu bulgu Aşama 2'nin sonucunu da açıklar."),
);

// 4. Aşama 2
const g = (grup, m, o = "ort") => a2[grup][m][o];
govde.push(
  h1("4. Aşama 2: Tahminin segmentasyona katkısı"),
  h2("4.1 Yöntem"),
  p("Aşama 1'in tahminlerinin katkısını yalıtmak için üç model, mimari ve eğitim ayarları dışında hiçbir farkı olmayacak biçimde eğitildi:"),
  madde([k("B: "), "4 görüntü kanalı (gizli olan sıfır) + 4 erişim kanalı."]),
  madde([k("B-mu: "), "B + 4 μ kanalı + 4 μ geçerlilik kanalı."]),
  madde([k("B-mu-sigma: "), "B-mu + 4 σ kanalı."]),
  p("Model, düz bir 3B U-Net'tir: 5 seviye, 24-48-96-192-384 kanal, instance norm + LeakyReLU, derin gözetim ve Dice + BCE kaybı (12,7 M parametre). Eğitim tarifi arama yapılmadan nnU-Net'ten alındı: SGD (Nesterov, momentum 0,99), öğrenme oranı 0,01 ve poly azalma, AMP, yığın 2, en fazla 80 epoch, sabır 10. Artırma: ayna, küçük döndürme ve ölçek, yoğunluk kayması. Eşikler (τ_WT, τ_TC, τ_ET ve küçük ET bileşenlerini silme eşiği) her model için doğrulamada aynı yöntemle seçildi. Karşılaştırma kuralları eğitimden önce yazıya geçirildi; birincil sonuç 15 kombinasyon ortalamasıdır, Holm düzeltmesi uygulanır."),
  h2("4.2 Sonuçlar"),
  tabloBasligi("Tablo 3. Aşama 2 modelleri, 15 kombinasyon ve gizli sekans sayısına göre (Dice %, TTA-8, eşikli)"),
  tablo(["Model", "15 komb. ort.", "WT", "TC", "ET", "0 gizli", "1 gizli", "2 gizli", "3 gizli"],
    ["B", "B-mu", "B-mu-sigma"].map((m) => [m, yuz(g("hepsi", m)), yuz(g("hepsi", m, "wt")), yuz(g("hepsi", m, "tc")), yuz(g("hepsi", m, "et")),
      yuz(g("gizli=0", m)), yuz(g("gizli=1", m)), yuz(g("gizli=2", m)), yuz(g("gizli=3", m))]),
    [2.4, 1.6, 1.1, 1.1, 1.1, 1.2, 1.2, 1.2, 1.2], { vurgu: (s) => s[0] === "B" }),
  p(""),
  p(`μ kanalları segmentasyonu iyileştirmedi, kötüleştirdi: B-mu − B = ${ga(V.asama2_fark[0])} puan, B-mu-sigma − B = ${ga(V.asama2_fark[1])} puan (ikisi de Holm sonrası p < 0,001). σ'nın μ'ye ek katkısı anlamlı değildir (${ga(V.asama2_fark[2])}). Kötüleşme hiç sekans gizli olmadığında (μ'nün gerçek değere eşit olduğu durumda) bile görülüyor; yani μ kanalları modelin dikkatini görüntü kanallarından uzaklaştırıyor.`),
  p("Olumsuz sonucun nedenini anlamak için önceden planlanmış üç analiz yaptık:"),
  madde([k("Kâhin ablasyonu: "), `B-mu'ya gizli μ yerine gerçek bölgesel ortalama verildiğinde ortalama Dice yalnız ${isaretli(+abl("B-mu", "kahin", "ort").fark)} puan arttı; yine B'nin altında kaldı. Aşama 1 kusursuz olsaydı bile μ, B'yi geçemeyecekti.`]),
  madde([k("σ = 0 ablasyonu: "), `B-mu-sigma'da σ sıfırlanınca Dice ${isaretli(+abl("B-mu-sigma", "sigma0", "ort").fark)} puan düştü; model σ'yı kullanıyor, ama büyük olasılıkla yalnız "bu sekans gizli" işareti olarak (erişim kanalının kopyası).`]),
  madde([k("Doz–yanıt: "), `Aşama 1'in görünüm başına hatası ile B-mu'nun kazancı arasında sıra korelasyonu ρ = ${sayi(doz[0].rho, 3)} [${sayi(doz[0].alt95, 3).replace('-', '−')}; ${sayi(doz[0].ust95, 3)}]. Tahmin daha doğru olduğunda kazanç artmıyor.`]),
  p("Sonuç olarak 32³ ızgaradaki bölgesel ortalama, tümörün sınırı ve iç yapısı hakkında segmentasyon ağının görüntülerden çıkaramadığı bir bilgi taşımıyor. Aşama 1'i bırakıp en iyi model olan B'yi daha düşük öğrenme oranıyla (0,002) sürdürdük (B-devam, en iyi epoch 110, doğrulama 0,764). B-devam, Aşama 3'ün başlangıç noktası ve karşılaştırma tabanıdır."),
);

// 5. Aşama 3
const uzSatir = (s) => {
  const b = uz[s][uzAnahtar(s, "B-devam")];
  const u = uz[s][uzAnahtar(s, "U")];
  return [`Yalnız ${SEK_AD[s]}`, `${yuz(b.ort)} (${yuz(b.wt)} / ${yuz(b.tc)} / ${yuz(b.et)})`, `${yuz(u.ort)} (${yuz(u.wt)} / ${yuz(u.tc)} / ${yuz(u.et)})`, ga(u.fark_ort), uzAnahtar(s, "U").split("@")[1]];
};
govde.push(
  h1("5. Aşama 3: Sekans uzmanları ve hibrit model"),
  h2("5.1 Fikir"),
  p("Aşama 2'nin en büyük kaybı tek sekans durumundaydı: B yalnız T1 verildiğinde 0,58, yalnız T1c ile 0,77 Dice alıyordu. Eksik sekansı tahmin etmeye çalışmak yerine her sekansı kendi başına en iyi kullanacak ağları eğitmeyi ve sonra bunları birleştirmeyi denedik. Bu, literatürün güncel yaklaşımıyla da örtüşür: yüksek skorlu yöntemlerin çoğu (mmFormer, RFNet, ShaSpec, UniME, LASSNet) sekans başına kodlayıcı, eksik sekansı maskeleyen füzyon ve sekans başına yardımcı kayıp kullanır."),
  h2("5.2 Sekans uzmanları"),
  p("Dört uzman (U1 = T1, U2 = T2, U3 = FLAIR, U4 = T1c) B-devam'dan başlatıldı ve 878 eğitim çekiminin hepsinde, her örnekte diğer üç sekans gizliyken eğitildi (lr 0,002 poly, en fazla 40 epoch, sabır 10). Model seçimi aynı tek sekans görünümüyle doğrulamada yapıldı."),
  tabloBasligi("Tablo 4. Yalnız tek sekans verildiğinde: B-devam ve uzman (Dice %, ort. (WT / TC / ET), TTA-8, 170 hasta)"),
  tablo(["Girdi", "B-devam", "Uzman", "Fark [%95 GA]", "Epoch"], ["t1n", "t2w", "t2f", "t1c"].map(uzSatir), [1.6, 3, 3, 2.4, 0.9]),
  p(""),
  sekil("sekil-tek-sekans.png", 15, pngOran("sekil-tek-sekans.png")),
  altyazi("Şekil 1. Tek sekans durumunda genel model (B-devam), uzman ve hibrit model. Dice ortalaması, TTA-8."),
  p("Dört uzman da genel modeli açık farkla geçti (hepsinde p < 0,0001). T1, T2 ve FLAIR'de kazanç en çok ET'de, T1c'de ise en çok WT'dedir. B-devam ile ağırlıklı karışımlar (0,25 / 0,5 / 0,75) hiçbir oranda uzmanı geçmedi: tek sekans durumunda genel model uzmana yeni bilgi katmıyor. Uzmanların eğitim eğrileri incelendiğinde U1'in 23. epoch'ta zirve yapıp aşırı uyuma başladığı, U2 ve U3'ün ise 40 epoch sınırına kadar hâlâ (yaklaşık 0,01) iyileştiği görüldü; bu ikisi daha uzun bir öğrenme oranı planından yararlanabilirdi."),
  h2("5.3 Hibrit model (U-Hibrit, U-Hibrit-B)"),
  sekil("sekil-hibrit-mimari.png", 15.5, pngOran("sekil-hibrit-mimari.png")),
  altyazi("Şekil 2. Hibrit modelin yapısı. Her sekans kendi uzmanının kodlayıcısından geçer; özellikler her seviyede maskeli ortalamayla birleşir."),
  madde([k("Kodlayıcılar: "), "her sekans kendi uzmanının kodlayıcısından geçer (yalnız kendi sekansı ve bir erişim kanalı)."]),
  madde([k("Füzyon: "), "5 seviyenin her birinde maskeli ortalama F = Σ aₘFₘ / Σ aₘ; ardından erişim vektörüne bağlı, sıfırdan başlayan bir kanal kapısı. Darboğazda dört sekans tanımlayıcısı arasında maskeli dikkat (γ = 0 ile başlayan artık)."]),
  madde([k("Çözücü: "), "B-devam'ın çözücüsü."]),
  madde([k("U-Hibrit-B: "), "ek olarak B-devam'ın 8 kanallı kodlayıcısı, eldeki bütün sekanslarla beşinci kol olarak ortalamaya her zaman katılır: F = (Σ aₘFₘ + F_B) / (Σ aₘ + 1). Parametre sayısı 37,1 M'den 45,1 M'ye çıkar."]),
  tabloBasligi("Tablo 0. Modellerin parametre sayıları (milyon)"),
  tablo(["Model", "Toplam", "Kodlayıcılar", "Çözücü", "Füzyon (kapı + dikkat)"], [
    ["B / B-devam / her uzman (3B U-Net)", "12,71", "7,96", "4,75", "—"],
    ["U-Hibrit (4 uzman kodlayıcısı)", "37,10", "31,81", "4,75", "0,54"],
    ["U-Hibrit-B (final; + B kodlayıcısı)", "45,06", "39,77", "4,75", "0,54"],
    ["Aşama 1 Transformer (karşılaştırma için)", "3,32", "—", "—", "—"],
  ], [4.2, 1.2, 1.6, 1.2, 2], { vurgu: (s) => s[0].startsWith("U-Hibrit-B") }),
  p(""),
  p("Parametrelerin %88'i kodlayıcılardadır; füzyon katmanları yalnız ~%1'dir. Hibritin gücü yeni, büyük bir katmandan değil, uzmanlardan devralınan kodlayıcılardan gelir."),
  p("Sıfırdan başlayan kapı ve artıklar sayesinde model ilk adımda \"uzmanların ortalaması + B'nin çözücüsü\" olarak başlar; uzmanların özellik uzayları hâlâ B'ninkine yakın olduğundan bu başlangıç doğrudan anlamlıdır (2 çekimlik denemede başlangıç doğrulaması B kolu ile 0,882, B kolu olmadan 0,838)."),
  p([k("Kayıp: "), "L = L_seg(birleşik) + 1,0 · L_seg(yardımcı) + 0,2 · Tversky_ET (α 0,3, β 0,7) + 0,2 · BCE(birleşik, sg(4 sekanslı tahmin)). Yardımcı terimde her örnekte eldeki sekanslardan rastgele biri tek başına aynı çözücüden geçirilir; bu, birleşik modellerin baskın sekansa yaslanıp zayıf sekansların kodlayıcılarını ihmal etmesini (\"açgözlü kısayol\") önler. Tversky terimi ET'de kaçırmayı yanlış alarmdan ağır cezalandırır. Son terim, modelin dört sekanslı tahmininin (gradyansız) eksik sekanslı tahmine öğretmenlik ettiği öz-damıtmadır."]),
  p([k("Eğitim: "), "ilk 3 epoch kodlayıcılar donuk; sonra kodlayıcıların öğrenme oranı çözücününkinin ¼'ü. SGD, poly lr, yığın 2. İki model Kaggle'da 2 × T4 GPU üzerinde aynı oturumda eğitildi; oturumlar haftalık kotaya göre zincirlendi ve her oturum bir öncekinin kaydından sürdü. U-Hibrit (B kolsuz) 26. epoch'ta zirve yapıp sabırla durdu; ana aday U-Hibrit-B sabır olmadan 100 epoch'a kadar eğitildi."]),
  sekil("sekil-egitim-egrisi.png", 15, pngOran("sekil-egitim-egrisi.png")),
  altyazi(`Şekil 3. Eğitim sırasında doğrulama Dice'ı (çekim başına sabit bir gizleme, TTA'sız). U-Hibrit-B en iyi e${eg["U-Hibrit-B"].en_iyi[0]}: ${sayi(eg["U-Hibrit-B"].en_iyi[1])}; U-Hibrit en iyi e${eg["U-Hibrit"].en_iyi[0]}: ${sayi(eg["U-Hibrit"].en_iyi[1])}.`),
  p(`U-Hibrit-B'nin doğrulama skoru 70. epoch'ta ${sayi(eg["U-Hibrit-B"].en_iyi[1])} ile zirve yaptı; 80–100 arasında öğrenme oranı sıfıra inerken ${sayi(0.785)}–${sayi(0.790)} bandında düz kaldı. Eğitim ile doğrulama arasındaki fark son epoch'larda yalnız ~0,01'dir; belirgin bir aşırı uyum yoktur ve daha fazla epoch'un getirisi sınırlı görünmektedir. Ölçümlerde 70. epoch'un ağırlıkları kullanıldı.`),
);

// 5.4 sonuçlar
const hepsiSatir = (m, ad) => {
  const v = O[m].hepsi;
  return [ad || m, yuz(v.wt), yuz(v.tc), yuz(v.et), yuz(v.ort), v.fark_ort ? ga(v.fark_ort) : "taban"];
};
const satirlar15 = [hepsiSatir("B-devam"), hepsiSatir("U-Hibrit")];
if (O["U-Hibrit-B"]) satirlar15.push(hepsiSatir("U-Hibrit-B"));
satirlar15.push(hepsiSatir(YON, `Yönlendirme (tek sekansta uzman, diğerlerinde ${YON.match(/\[(.*)\]/)[1]})`));
const kombModeller = ["B-devam", "U-Hibrit"].concat(O["U-Hibrit-B"] ? ["U-Hibrit-B"] : []).concat([YON]);
const kombSirasi = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011", "1110", "1101", "1011", "0111", "1111"];
const kombSatir = (kd) => {
  const vals = kombModeller.map((m) => O[m]["acik" + kd].ort);
  const enIyi = Math.max(...vals);
  return [acikAd(kd)].concat(vals.map((v) => (v === enIyi ? `${yuz(v)} ●` : yuz(v))));
};
const grupSatir = (gr, ad) => [ad].concat(kombModeller.map((m) => yuz(O[m][gr].ort)));
const kaybeden = kombSirasi.filter((kd) => O[HB]["acik" + kd].ort < bd["acik" + kd].ort);
govde.push(
  h2("5.4 Sonuçlar: 15 kombinasyon"),
  tabloBasligi("Tablo 5. 15 kombinasyon ortalaması (Dice %, TTA-8, 170 hasta); fark B-devam'a göre, %95 GA"),
  tablo(["Model", "WT", "TC", "ET", "Ort.", "Fark [%95 GA]"], satirlar15, [4.2, 1, 1, 1, 1, 2.6], { vurgu: (s) => s[0] === HB }),
  p(""),
  sekil("sekil-sekans-sayisi.png", 15, pngOran("sekil-sekans-sayisi.png")),
  altyazi("Şekil 4. Açık sekans sayısına göre Dice ortalaması. Kazancın büyük kısmı az sekanslı durumlardan geliyor."),
  p(`${HB}, 15 kombinasyon ortalamasında B-devam'ı ${ga(hb.hepsi.fark_ort)} puan geçti. Kazanç sekans azaldıkça büyüyor: dört sekansta ${isaretli(hb.gizli0.ort - bd.gizli0.ort)}, üç sekansta ${isaretli(hb.gizli1.ort - bd.gizli1.ort)}, iki sekansta ${isaretli(hb.gizli2.ort - bd.gizli2.ort)}, tek sekansta ${isaretli(hb.gizli3.ort - bd.gizli3.ort)} puan. ${HB} 15 kombinasyonun ${15 - kaybeden.length}'inde B-devam'dan yüksek${kaybeden.length ? `; geride kaldığı ${kaybeden.map(acikAd).join(", ")} kombinasyonunda fark ${kaybeden.map((kd) => isaretli(O[HB]["acik" + kd].ort - bd["acik" + kd].ort)).join(", ")} puandır` : ""}. Bölge bazında en büyük kazanç ET'dedir (${isaretli(hb.hepsi.fark_et.fark)}).`),
  p(`Tek sekans durumunda uzmanlar hibritten hâlâ iyidir (tek sekans ortalaması: uzman ${yuz(O["Uzman"].gizli3.ort)}, ${HB} ${yuz(hb.gizli3.ort)}). Bu nedenle tek sekansta uzmanı, diğer durumlarda hibriti kullanan basit yönlendirme kuralı en iyi ortalamayı verdi: ${yuz(O[YON].hepsi.ort)}.`),
  tabloBasligi("Tablo 6. Kombinasyon başına Dice ortalaması (%); ● satırın en iyisi"),
  tablo(["Açık sekanslar"].concat(kombModeller.map((m) => (m.startsWith("Yönlendirme") ? "Yönlendirme" : m))),
    kombSirasi.map(kombSatir).concat([grupSatir("hepsi", "15 kombinasyon ortalaması")]),
    [3.2].concat(kombModeller.map(() => 1.5)), { vurgu: (s) => s[0].startsWith("15 kombinasyon") }),
  p(""),
);

// 5.5 Ek deney: bilgi matrisi
const BMx = V.bilgi_matrisi;
if (BMx) {
  const r = BMx.r2;
  const r2Satir = (ad, a) => [ad, sayi(r["s3_" + a].tam, 2), sayi(r["s3_" + a].yerel, 2), `${r["s3_" + a].tam_kazanir}/28`, sayi(r["s4_" + a].tam, 2), sayi(r["s4_" + a].yerel, 2)];
  const zarSatir = ([ad, z]) => [ad, yuz(z.yalniz), `${yuz(z.tahmin)} (${isaretli(z.tahmin - z.yalniz)} [${isaretli(z.ga[0])}; ${isaretli(z.ga[1])}])`, yuz(z.gercek)];
  const hepsiZ = BMx.zar[0][1];
  govde.push(
    h2("5.5 Ek deney: Bir sekanstan diğerleri hakkında ne bilinebilir?"),
    p("Aşama 1, eksik sekansın parlaklığının eldeki sekanslardan ne kadar tahmin edilebildiğini sormuştu. Bu ek deneyde aynı soruyu segmentasyon için öğrenilmiş özellik düzeyinde ve sistematik olarak sorduk: yalnız T1 verildiğinde T1c, T2 ve FLAIR hakkında; T1 + T2 verildiğinde T1c ve FLAIR hakkında … ne bilinebilir? Her hedef sekans için diğer üçünün 7 alt kümesi, toplam 28 (eldeki küme, hedef) çifti incelendi."),
    madde([k("Düzen: "), "U-Hibrit-B (e70) tamamen donuk tutuldu. Her uzman kodlayıcısı yalnız kendi sekansını gördüğünden sekans m'nin özelliği F_m eldeki kümeden bağımsızdır; 16³ (192 kanal) ve 8³ (384 kanal) seviyelerinde bir kez çıkarılıp önbelleğe alındı."]),
    madde([k("Tamamlayıcı (attention): "), "her sekansın kendi giriş projeksiyonu vardır; eldeki sekansların tokenları önce birbirine bakar (öz-dikkat), sonra eksik sekansın her konumu için bir sorgu (hedef kimliği + konum + eldeki sekansların aynı konumdaki ortalaması) iki çapraz dikkat bloğuyla eldeki bütün konumlara bakar ve F̂_m'yi üretir. Kayıp beyin tokenlarında normalize özellikte MSE; 60 epoch."]),
    madde([k("Referanslar: "), "konum atlası (hastaya bakmayan konum ortalaması; R² = 0 noktası) ve yerel doğrusal model (yalnız aynı konumdaki eldeki özelliklerin doğrusal haritası, dikkat yok)."]),
    madde([k("Dice sondası: "), "tahmin edilen F̂_m, dondurulmuş hibrite 16³ ve 8³ seviyelerinde eksik sekansın yerine verildi. Üç durum kıyaslandı: yalnız eldekiler, eldekiler + tahmin, eldekiler + gerçek F_m (yalnız bu iki seviyede; düzeneğin tavanı)."]),
    tabloBasligi("Tablo 9. Eksik sekansın uzman özelliklerinin tahmini: R² (atlasa göre), 28 çiftin ortalaması, 185 doğrulama çekimi"),
    tablo(["Bölge", "16³ attention", "16³ yerel", "Attention önde", "8³ attention", "8³ yerel"], [
      r2Satir("Beyin", "beyin"), r2Satir("Tümör (WT)", "WT"), r2Satir("ET", "ET"), r2Satir("Sağlam doku", "saglam"),
    ], [2.4, 1.5, 1.5, 1.6, 1.5, 1.5]),
    p(""),
    sekil("sekil-bilgi-matrisi.png", 16, pngOran("sekil-bilgi-matrisi.png")),
    altyazi("Şekil 6. Bilgi matrisi: eldeki sekans(lar)dan hedef sekansın ET bölgesindeki uzman özelliklerinin R²'si (16³, attention'lı model)."),
    tabloBasligi("Tablo 10. Dice sondası: tahmin edilen özellik segmentasyona bir şey katıyor mu? (Dice %, TTA'sız, 170 hasta; %95 GA)"),
    tablo(["Durum", "Yalnız eldekiler", "+ tahmin edilen özellik", "+ gerçek özellik (tavan)"], BMx.zar.map(zarSatir), [3.2, 1.8, 3, 2]),
    p(""),
    p([k("Bulgular. "), `Eksik sekansın uzman özelliklerinin tümör bölgesinde yaklaşık %${Math.round(r.s3_WT.tam * 100)}'i, ET'de %${Math.round(r.s3_ET.tam * 100)}'si eldeki sekanslardan tahmin edilebiliyor; tek bir sekanstan bile %66–73. Sağlam dokuda bu oran yalnız %${Math.round(r.s3_saglam.tam * 100)}: uzman özellikleri tümörde sekanslar arası ortak "burada tümör var" bilgisini, sağlam dokuda ise sekansa özgü dokuyu taşıyor. Uzak konumlara bakabilen attention modeli, yalnız aynı konuma bakan doğrusal modeli ortalama yalnız ${sayi(r.s3_WT.tam - r.s3_WT.yerel, 3)} R² farkla geçiyor.`]),
    p(`Buna karşın tahmin edilen özellikler segmentasyona hiçbir şey katmadı: 28 çiftin ortalamasında Dice ${yuz(hepsiZ.yalniz)} → ${yuz(hepsiZ.tahmin)} (${isaretli(hepsiZ.tahmin - hepsiZ.yalniz)} puan), oysa gerçek özellik aynı seviyelerde ${isaretli(hepsiZ.gercek - hepsiZ.yalniz)} puan kazandırıyor. Tek istisna en zayıf girdi: yalnız T1 varken T2 tahmini küçük ama anlamlı bir artı veriyor (FLAIR tahmininde fark sınırda). Yorumumuz: eksik sekansın tahmin edilebilen kısmı, modelin eldeki sekanslardan zaten bildiği tekrar niteliğinde bilgidir; segmentasyona değer katan, tam da tahmin edilemeyen ve o sekansa özgü olan kısımdır. Bu, Aşama 1'in parlaklık düzeyindeki olumsuz sonucunu öğrenilmiş özellik düzeyinde ikinci, bağımsız bir yoldan doğrular ve eksik sekansı tahmin etmek yerine eldeki her sekansı ayrı bir uzmanla kullanma kararını destekler. Sınır: hibritin çözücüsü tahmin edilen özelliklerle yeniden eğitilmedi; ancak gerçek özellikle bile bu seviyelerdeki tavan küçüktür.`),
  );
}

// 5.6 Kilitli test
if (T) {
  const tSatir = (m, ad) => {
    const v = T[m].hepsi;
    return [ad || m, yuz(v.y_wt), yuz(v.y_tc), yuz(v.y_et), yuz(v.y_ort), v.fark_y_ort ? ga(v.fark_y_ort) : "taban"];
  };
  const tGrup = (gr, ad) => [ad, yuz(tY("B-devam", gr)), yuz(tY(HB, gr)), ga(tFark(HB, gr)), yuz(O["B-devam"][gr].ort), yuz(O[HB][gr].ort)];
  govde.push(
    h2("5.6 Kilitli test"),
    p(`Test bölmesi (188 çekim, 170 hasta) model seçimi bittikten sonra bir kez ölçüldü. Ağırlıklar doğrulamada seçilenlerdir (B-devam e110, U-Hibrit-B e70, U-Hibrit e26, dört uzman); protokol doğrulamayla aynıdır: 15 kombinasyon, TTA-8, eşik 0,5, son işlem yok, hasta düzeyinde eşleştirilmiş önyükleme. Dice hem 128³ ızgarada hem de tahmin özgün 240 × 240 × 155 ızgaraya geri örneklenerek ölçüldü; aşağıdaki sayılar özgün ızgaradadır (iki ızgara arasındaki fark en çok ${sayi(tIzgaraFarki * 100, 2)} puan). Ölçüm Kaggle'da tek bir T4 GPU'da yaklaşık 3 saat sürdü.`),
    tabloBasligi("Tablo 11. Kilitli test, 15 kombinasyon ortalaması (Dice %, özgün ızgara, TTA-8, 170 hasta); fark B-devam'a göre, %95 GA"),
    tablo(["Model", "WT", "TC", "ET", "Ort.", "Fark [%95 GA]"],
      [tSatir("B-devam"), tSatir("U-Hibrit"), tSatir(HB), tSatir(YON, `Yönlendirme (tek sekansta uzman, diğerlerinde ${YON.match(/\[(.*)\]/)[1]})`)],
      [4.2, 1, 1, 1, 1, 2.6], { vurgu: (s) => s[0] === HB }),
    p(""),
    tabloBasligi(`Tablo 12. Kilitli testte açık sekans sayısına göre ${HB} ve B-devam (Dice %); son iki sütun doğrulama`),
    tablo(["Açık sekans", "B-devam (test)", `${HB} (test)`, "Fark [%95 GA]", "B-devam (doğr.)", `${HB} (doğr.)`],
      [tGrup("gizli3", "1 sekans"), tGrup("gizli2", "2 sekans"), tGrup("gizli1", "3 sekans"), tGrup("gizli0", "4 sekans"), tGrup("hepsi", "15 kombinasyon")],
      [2, 1.6, 1.6, 2.4, 1.6, 1.6], { vurgu: (s) => s[0] === "15 kombinasyon" }),
    p(""),
    p([k("Bulgular. "), `Doğrulamadaki örüntü testte de görüldü. ${HB}, B-devam'ı ${ga(tFark(HB))} puan geçti (doğrulamada ${ga(hb.hepsi.fark_ort)}); 15 kombinasyonun ${tUstun}'inde tabandan yüksek. Kazanç yine sekans azaldıkça büyüyor: dört sekansta ${isaretli(tFark(HB, "gizli0").fark)}, tek sekansta ${isaretli(tFark(HB, "gizli3").fark)} puan. U-Hibrit ise ${yuz(tY("U-Hibrit"))} ile ikisinin arasında kaldı. İki model de testte doğrulamadakinden biraz yüksek skor aldı (B-devam ${yuz(bd.hepsi.ort)} → ${yuz(tY("B-devam"))}, ${HB} ${yuz(hb.hepsi.ort)} → ${yuz(tY(HB))}); modeller arası farkın aynı kalması, bu kaymanın iki bölmenin hasta karışımından geldiğiyle ve doğrulamadaki seçimlerin teste belirgin bir iyimserlik taşımadığıyla tutarlıdır. Doğrulamada tek sekansta uzmanlar hibritten iyiydi; testte bu fark kayboldu (tek sekans ortalaması: uzman ${yuz(T["Uzman"].gizli3.y_ort)}, ${HB} ${yuz(tY(HB, "gizli3"))}), bu yüzden yönlendirme testte hibrite bir şey eklemedi (${yuz(tY(YON))}).`]),
    ...(fs.existsSync(path.join(D, "sekil-ornek-segmentasyon.png")) ? [
      p("Final modelin çıktısına bir örnek aşağıdadır. Hasta, seçici olmamak için önceden sabitlenmiş bir kuralla seçildi: yalnız T1 verildiğindeki kazancı ET içeren doğrulama çekimleri arasında medyana en yakın olan çekim. Tek bir hastadan genelleme yapılamaz; bu hastada örneğin T1c yokken hibrit tabanın biraz gerisinde kalıyor. Sayısal karşılaştırma yukarıdaki 170 hastalık ölçümlerdedir."),
      sekil("sekil-ornek-segmentasyon.png", 15.5, pngOran("sekil-ornek-segmentasyon.png")),
      altyazi("Şekil 0. Tipik bir doğrulama hastasında (BraTS-GLI-00630-001) B-devam ve U-Hibrit-B, dört sekans durumunda. Yeşil: ödem, kırmızı: nekroz, sarı: kontrast tutan tümör. Dice değerleri bütün 3B hacim için; TTA'sız. Final defterinin 12. bölümünde üretildi."),
    ] : []),
  );
}

// 6. Literatür
const lit = [
  ["HeMIS (UniME tablosu)", "59,8", "40,4", "37,4", "45,9", "test, 1 mm"],
  ["Zhou ve ark. 2020 (BraTS 2018)", "59,7", "48,3", "37,6", "48,5", "BraTS 2018"],
  ["U-HVED (UniME tablosu)", "83,8", "71,4", "58,4", "71,2", "test, 1 mm"],
  ["mmFormer (UniME tablosu)", "87,5", "78,5", "66,1", "77,4", "test, 1 mm"],
  ["RFNet (UniME tablosu)", "87,6", "79,2", "66,9", "77,9", "test, 1 mm"],
  ["PMTM (2026)", "87,7", "82,7", "71,0", "80,5", "test, 1 mm, 200 ep."],
  ["M3AE (UniME tablosu)", "89,0", "83,0", "73,2", "81,7", "test, 1 mm"],
  ["LASSNet (2026)", "90,5", "85,5", "73,6", "83,2", "test, 1 mm, 1 680 ep."],
  ["IM-Fuse (2025)", "90,2", "85,5", "74,3", "83,3", "test, 1 mm, 1 000 ep."],
  ["UniME (2026)", "90,4", "84,5", "75,6", "83,5", "test, 96³ kırpma"],
];
const bizLit = [["Bizim B (e77)", "84,5", "76,1", "64,9", "75,2", "doğrulama, 1,9 mm"]].concat(
  ["B-devam", "U-Hibrit"].concat(O["U-Hibrit-B"] ? ["U-Hibrit-B"] : []).concat([YON]).map((m) => {
    const v = O[m].hepsi;
    return [`Bizim ${m.startsWith("Yönlendirme") ? "yönlendirme" : m}`, yuz(v.wt), yuz(v.tc), yuz(v.et), yuz(v.ort), "doğrulama, 1,9 mm"];
  })).concat(T ? [[`Bizim ${HB} (kilitli test)`, yuz(T[HB].hepsi.y_wt), yuz(T[HB].hepsi.y_tc), yuz(T[HB].hepsi.y_et), yuz(tY(HB)), "test, 1,9 mm model, özgün ızgara"]] : []);
const tekLit = (s, satirAd, uzm, mm, uni, imf) => {
  const u = uz[s][uzAnahtar(s, "U")];
  return [satirAd, `${yuz(u.wt)} / ${yuz(u.tc)} / ${yuz(u.et)}`, mm, uni, imf];
};
govde.push(
  h1("6. Literatürle karşılaştırma"),
  p("Aşağıdaki sayılar aynı veri setinde (BraTS 2023 GLI) 15 kombinasyon ortalaması bildiren çalışmalardandır. Doğrudan bir sıralama olarak okunmamalıdır: (i) makaleler özgün 1 mm çözünürlükte kırpılmış küplerle çalışıyor, biz bütün beyni 1,9 mm'ye indiriyoruz; (ii) makalelerin sayıları test bölmesinde, bizimkiler (kilitli test satırı dışında) doğrulamada; bölmeler de makalelerinkiyle aynı değil; (iii) eğitim bütçeleri bizimkinin 10–20 katı (200–1 700 epoch, 48 GB GPU'lar); (iv) aynı yöntemin skoru makaleden makaleye 5–15 puan oynuyor (ör. mmFormer'ın ET'si IM-Fuse tablosunda 73,6, UniME tablosunda 66,1)."),
  tabloBasligi("Tablo 7. 15 kombinasyon ortalaması, BraTS 2023 GLI (Dice %)"),
  tablo(["Yöntem", "WT", "TC", "ET", "Ort.", "Not"], lit.concat(bizLit), [4, 1, 1, 1, 1, 2.6], { vurgu: (s) => s[0].startsWith("Bizim") }),
  p(""),
  sekil("sekil-literatur.png", 14.5, pngOran("sekil-literatur.png")),
  altyazi("Şekil 5. 15 kombinasyon ortalaması. Mavi: bizim modeller (doğrulama, 1,9 mm). Gri: makalelerin bildirdiği test sonuçları (1 mm). mmFormer, RFNet, M3AE, U-HVED ve HeMIS değerleri UniME tablosundan; Zhou ve ark. BraTS 2018."),
  tabloBasligi("Tablo 8. Tek sekans durumunda (WT / TC / ET, Dice %)"),
  tablo(["Girdi", "Bizim uzman", "mmFormer (UniME tab.)", "UniME", "IM-Fuse"], [
    tekLit("t1n", "Yalnız T1", null, "77,1 / 65,0 / 39,1", "83,1 / 73,4 / 55,4", "83,0 / 75,4 / 56,3"),
    tekLit("t2w", "Yalnız T2", null, "85,9 / 65,8 / 46,6", "89,2 / 75,7 / 61,1", "88,7 / 76,5 / 59,6"),
    tekLit("t2f", "Yalnız FLAIR", null, "89,3 / 64,7 / 42,0", "91,9 / 77,0 / 60,0", "91,8 / 78,8 / 59,5"),
    tekLit("t1c", "Yalnız T1c", null, "77,1 / 84,7 / 79,8", "84,5 / 90,1 / 87,0", "83,7 / 90,5 / 83,5"),
  ], [1.8, 2.2, 2.2, 2.2, 2.2]),
  p(""),
  p(`Yerimiz özetle şöyle: 15 kombinasyon ortalamasında ${HB} (${yuz(hb.hepsi.ort)}) ve yönlendirme (${yuz(O[YON].hepsi.ort)}) RFNet ve mmFormer düzeyinin biraz üzerinde, en iyi yöntemlerin (UniME, IM-Fuse, LASSNet; ~83) yaklaşık ${Math.round(83.3 - O[YON].hepsi.ort * 100)} puan altındadır.${T ? ` Kilitli testte ${HB}'nin ${yuz(tY(HB))} skoru bu konumu değiştirmiyor: PMTM (80,5) düzeyinde, en iyilerin yaklaşık ${Math.round(83.3 - tY(HB) * 100)} puan altında.` : ""} Tek sekansta uzmanlarımız, UniME protokolündeki mmFormer'ı dört sekansın dördünde de geçiyor (ET'de T1'de +10,6, T2'de +9,0, FLAIR'de +12,8 puan), en iyilerin ise 2–6 puan altında kalıyor. Farkın en büyük kısmı WT'dedir; bu, 1,9 mm'de tümör sınırının kabalaşmasıyla uyumludur. Referans aldığımız Zhou ve ark. (2020; BraTS 2018, 128³) ile aradaki fark ise yaklaşık ${Math.round(hb.hepsi.ort * 100 - 48.5)} puandır; ancak veri seti farklı olduğundan bu karşılaştırma yalnız yöntemsel ilerlemeyi gösterir.`),
);

// 7. Tartışma
govde.push(
  h1("7. Tartışma"),
  h2("7.1 Aşama 1 neden yardımcı olmadı?"),
  p("Aşama 1'in tahmin görevi kendi ölçütleriyle başarılıydı: atlas ve kopya referanslarını geçti, normal dokuda belirsizliği iyi kalibre etti. Ancak segmentasyon için asıl önemli olan bilgi, yani T1c'deki kontrast tutan halkanın varlığı ve yeri, diğer sekanslarda fiziksel olarak bulunmuyor. 32³'lük bölgesel ortalama ise sınır bilgisini zaten kaybediyor. Kâhin ablasyonu bunu doğrudan gösterdi: gerçek değeri verdiğimizde bile kazanç +2 puan civarında kaldı ve B'yi geçmeye yetmedi. Ek kanalların bir maliyeti de oldu: hiç sekans gizli değilken bile B-mu, B'den kötüydü. Önceden kayıtlı ölçütlerle elde edilmiş bu olumsuz sonuç, projenin yön değiştirmesinin gerekçesidir. Ek deney (§5.5) aynı sonuca öğrenilmiş özellik düzeyinde de ulaştı: eksik sekansın özelliklerinin büyük kısmı tahmin edilebiliyor, ama tahmin edilebilen kısım segmentasyona yeni bilgi taşımıyor."),
  h2("7.2 Uzmanlaşma neden işe yaradı?"),
  p(`Genel model her eğitim adımında farklı bir sekans kombinasyonu görür; tek sekans durumları eğitimin yalnız yaklaşık %30'unu oluşturur ve kapasitesi dört sekanslı durumlara göre paylaşılır. Uzman ise yalnız bir görevi çözer. Hibrit model bu uzman kodlayıcılarını korur (düşük kodlayıcı öğrenme oranı, sekans başına yardımcı kayıp) ve aynı zamanda B'nin çok sekanslı bilgisini çözücü ve beşinci kol üzerinden kullanır. Kazancın az sekanslı durumlarda toplanması bu açıklamayla tutarlıdır. B kollu model 15 kombinasyon ortalamasında B kolsuz modeli ${isaretli(hb.hepsi.ort - uh.hepsi.ort)} puan geçti ve dört sekanslı durumda bile B-devam'ın önüne geçti (${isaretli(hb.gizli0.ort - bd.gizli0.ort)}). Ancak bu fark yalnız B kolundan gelmiyor olabilir: iki kolun etkisi aynı epoch'ta küçüktü (41. epoch'ta yaklaşık +0,001); B kollu model aşırı uyuma daha geç girdi ve sabırsız sürdürüldüğünde 70. epoch'a kadar iyileşti, B kolsuz model ise sabır kuralıyla 36. epoch'ta durdu. Kazancın ne kadarının B kolundan, ne kadarının uzun eğitimden geldiği ayrıştırılamıyor.`),
  h2("7.3 Sınırlılıklar"),
  madde([k("Çözünürlük: "), "1,9 mm voksel ET'nin ince halkasını ve tümör sınırlarını kabalaştırıyor. Etiketin kendisi bile bu ızgarada ET'de 0,93 Dice'ın üzerine çıkamıyor. Literatürle WT farkının büyük kısmı buradan kaynaklanıyor."]),
  T
    ? madde([k("Seçim iyimserliği: "), `en iyi epoch'lar ve eşikler doğrulamada seçildi. Kilitli testte skorlar düşmedi (${HB} doğrulama ${yuz(hb.hepsi.ort)}, test ${yuz(tY(HB))}) ve tabana göre fark aynı büyüklükte kaldı; ancak test tek bir bölmedir ve hasta karışımına bağlı oynama taşır.`])
    : madde([k("Doğrulama iyimserliği: "), "en iyi epoch'lar ve eşikler doğrulamada seçildi; sayılar kilitli test setinde birkaç puan düşebilir. Test setini ölçmek için özgün BraTS arşivi gerekiyor ve bu ölçüm henüz yapılmadı."]),
  T
    ? madde([k("Ölçüm ızgarası ve HD95: "), `doğrulama Dice'ı 128³ ızgarada hesaplandı; testte özgün 240 × 240 × 155 ızgarada da ölçüldü ve iki ızgara arasındaki fark ${sayi(tIzgaraFarki * 100, 2)} puanı geçmedi. Sınır doğruluğunu ölçen HD95 hesaplanmadı.`])
    : madde([k("Ölçüm ızgarası: "), "Dice 128³ ızgarada hesaplandı; makaleler özgün 240 × 240 × 155 ızgarada ölçüyor. Kodumuz özgün ızgarada Dice ve HD95'i hesaplayabiliyor, ancak bu da test aşamasına kaldı."]),
  madde([k("Tek tohum: "), "her model tek tohumla eğitildi; tohum varyansı ölçülmedi. Bildirilen GA'lar hasta örneklemesinin belirsizliğini kapsıyor, eğitim rastgeleliğini kapsamıyor."]),
  madde([k("Hesap bütçesi: "), "eğitimler bir dizüstü RTX 4050 (6 GB) ve Kaggle'ın haftalık 30 saatlik T4 kotasıyla yapıldı. Uzmanlar 40, hibrit 100 epoch'la sınırlıydı; literatürdeki yöntemler 200–1 700 epoch eğitiliyor."]),
  madde([k("Kapasite ve hesap farkı: "), "hibrit model genel modelden büyüktür (U-Hibrit 37,1 M, U-Hibrit-B 45,1 M parametre; B 12,7 M) ve toplamda daha uzun eğitilmiştir (B-devam + uzmanlar + hibrit). Kazancın ne kadarının yöntemden, ne kadarının ek kapasite ve hesaptan geldiği ayrıştırılmadı; bunun için aynı parametre ve adım bütçesine sahip bir genel model kontrolü gerekir."]),
  madde([k("Yöntemin özgünlüğü: "), "hibritin yapı taşları (sekans başına kodlayıcı, maskeli füzyon, sekans başına yardımcı kayıp, öz-damıtma, ET için Tversky) literatürden alınmıştır. Bu çalışmanın farkı, kodlayıcıları tek sekans uzmanlarından ve genel modelden başlatması ve genel modeli beşinci kol olarak korumasıdır."]),
  madde([k("Ablasyonlar: "), "hibrit modelin bileşenlerinin (yardımcı kayıp, Tversky, tutarlılık, kapı) tek tek katkısı ölçülmedi."]),
);

// 8. Sonuç
govde.push(
  h1("8. Sonuç ve gelecek çalışma"),
  p(`Bu projede eksik MR sekanslarıyla glioma segmentasyonunu üç aşamada inceledik. Gizli sekansın bölgesel yoğunluğunu tahmin etmek kendi başına başarılı olsa da segmentasyona katkı sağlamadı; bunu önceden kayıtlı bir karşılaştırma ve kâhin ablasyonuyla gösterdik. Sekans uzmanları ve onları genel modelle birleştiren hibrit model ise 15 kombinasyonun tamamında anlamlı bir iyileşme sağladı (${yuz(bd.hepsi.ort)} → ${yuz(hb.hepsi.ort)}; yönlendirme ile ${yuz(O[YON].hepsi.ort)}). Kazanç en çok, klinik olarak en zor durum olan az sekanslı girdilerde ortaya çıktı.${T ? ` Kilitli test bölmesinde bir kez yapılan ölçüm bu sonucu doğruladı: ${yuz(tY("B-devam"))} → ${yuz(tY(HB))} (${ga(tFark(HB))} puan), 15 kombinasyonun ${tUstun}'inde tabandan yüksek.` : ""}`),
  p("Sonraki adımlar önem sırasıyla şunlardır:"),
  T
    ? madde("Özgün ızgarada HD95 ile sınır doğruluğunun ölçülmesi ve test bölmesinde tümör boyutuna göre hata analizi.")
    : madde("Kilitli test setinde, doğrulamada seçilmiş model ve eşiklerle tek bir ölçüm; özgün ızgarada Dice ve HD95."),
  madde("Özgün çözünürlükte bir iyileştirme aşaması (ör. ET için yerel, yüksek çözünürlüklü bir ikinci ağ); WT ve ET farkının büyük kısmı buradan kapanabilir."),
  madde("Literatürle doğrudan kıyas için IM-Fuse'un herkese açık bölmesiyle yeniden eğitim."),
  madde("Hibrit modelin ablasyonları ve ek tohumlarla tekrar; U2 ve U3 uzmanları için daha uzun öğrenme oranı planı."),
);

// Kaynaklar
const kaynaklar = [
  "Zhou T., Canu S., Vera P., Ruan S. (2020). Brain tumor segmentation with missing modalities via latent multi-source correlation representation. MICCAI 2020. arXiv:2003.08870.",
  "Baid U. ve ark. (2021). The RSNA-ASNR-MICCAI BraTS 2021 benchmark on brain tumor segmentation and radiogenomic classification. arXiv:2107.02314.",
  "Isensee F. ve ark. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods 18, 203–211.",
  "Havaei M. ve ark. (2016). HeMIS: Hetero-modal image segmentation. MICCAI 2016.",
  "Dorent R. ve ark. (2019). Hetero-modal variational encoder-decoder for joint modality completion and segmentation (U-HVED). MICCAI 2019.",
  "Ding Y. ve ark. (2021). RFNet: Region-aware fusion network for incomplete multi-modal brain tumor segmentation. ICCV 2021.",
  "Zhang Y. ve ark. (2022). mmFormer: Multimodal medical transformer for incomplete multimodal learning of brain tumor segmentation. MICCAI 2022.",
  "Wang H. ve ark. (2023). Multi-modal learning with missing modality via shared-specific feature modelling (ShaSpec). CVPR 2023.",
  "Liu H. ve ark. (2023). M3AE: Multimodal representation learning for brain tumor segmentation with missing modalities. AAAI 2023. arXiv:2303.05302.",
  "IM-Fuse (2025). MICCAI 2025. https://papers.miccai.org/miccai-2025/0437-Paper0747.html · https://github.com/AImageLab-zip/IM-Fuse",
  "UniME (2026). arXiv:2604.22177. https://github.com/Hooorace-S/UniME",
  "PMTM (2026). arXiv:2610.26457.",
  "LASSNet (2026). arXiv:2609.06733.",
  "Salehi S. S. M., Erdogmus D., Gholipour A. (2017). Tversky loss function for image segmentation using 3D fully convolutional deep networks. MLMI 2017.",
];
govde.push(
  h1("Kaynaklar"),
  ...kaynaklar.map((t, j) => new Paragraph({ spacing: { after: 80 }, indent: { left: 400, hanging: 400 }, children: [new TextRun({ text: `[${j + 1}] ${t}`, size: 20 })] })),
);

// Ek
govde.push(
  h1("Ek A. Kod ve yeniden üretim"),
  p("Kodun tamamı proje deposundadır. Başlıca dosyalar:"),
  tablo(["Dosya", "İçerik"], [
    ["codebase/A-asama1.ipynb", "Aşama 1: veri, Transformer, eğitim ve 28 koşul ölçümü"],
    ["codebase/asama2_paket.py", "Aşama 1 tahminlerini çapraz üretimle paketleme, sızıntı denetimleri"],
    ["codebase/asama2_veri.py · asama2_model.py · asama2_egitim.py", "Veri ve gizleme, 3B U-Net, sürdürülebilir eğitim"],
    ["codebase/asama2_degerlendirme.py", "15 alt küme, eşik seçimi, önyükleme + Holm, ablasyonlar, doz–yanıt, kilitli test"],
    ["codebase/asama3_uzman.py", "Sekans uzmanlarının eğitimi ve tek sekans ölçümü"],
    ["codebase/asama3_hibrit.py", "U-Hibrit / U-Hibrit-B modeli ve eğitimi"],
    ["codebase/asama3_olc15.py", "15 kombinasyon, TTA-8, yönlendirme ve önyükleme ölçümü; --bolum test ile kilitli test"],
    ["codebase/asama3_bilgi_matrisi.py", "Ek deney: eksik sekansın uzman özelliklerinin tahmini, R² ve Dice sondası"],
    ["codebase/kaggle-hibrit/", "Kaggle koşucusu ve oturumlar arası sürdürme"],
    ["codebase/kaggle-test/", "Kilitli testin Kaggle'da (tek T4) bir kez çalıştırılması"],
    ["codebase/AnnBRATs-final.ipynb", "Final defteri: bütün sonuçları kayıtlı tablolardan yeniden üretir, final modelle örnek çıkarım yapar"],
  ], [4, 6]),
  p(""),
  p("Bütün eğitimler kesintiye dayanıklıdır: her epoch sonunda son.pt ve en_iyi.pt kaydedilir; sürdürülen koşunun kesintisiz koşuyla bit düzeyinde aynı sonucu verdiği sınandı. Gizleme dizisi (tohum, epoch, çekim) ile belirlendiğinden karşılaştırılan modeller aynı örnekleri aynı sırayla görür."),
);

const doc = new Document({
  creator: "AnnBRATs",
  title: "Eksik MR Sekanslarıyla Beyin Tümörü Segmentasyonu — Final Raporu",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 44, bold: true, color: "1F3B5C" }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3B5C" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true, color: "2A4F7A" }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [{ reference: "madde", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } },
    ] }],
  },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "52514E" })] })] }) },
    children: govde,
  }],
});

Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(path.join(D, "AnnBRATs-final-raporu.docx"), b);
  console.log("yazıldı:", HB, YON);
});
