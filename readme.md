# 📝 Hibrit OCR-LLM Sınav Değerlendirme Sistemi

Bu proje, el yazılı öğrenci sınav kağıtlarının otomatik olarak okunması (OCR), Yapay Zeka (LLM) ile onarılması ve önceden belirlenmiş bir cevap anahtarına (rubrik) göre otomatik olarak puanlanması için geliştirilmiş tam otomatik bir değerlendirme (pipeline) sistemidir.

🎓 **Bu proje, TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı kapsamında desteklenmiştir.**

🎥 **[Uçtan Uca Sistem Demosunu İzlemek İçin Tıklayın](https://youtu.be/_bLACFkj5cY?si=wAtj7uxsWdV4rthK)**
--------------------------------------------------------

## 🎯 Projenin Amacı ve Mimari

Öğretmenlerin sınav okuma yükünü hafifletmeyi amaçlayan bu sistem 4 ana katmandan oluşur:

1. **JSON Çıkarıcı:** Öğretmenin hazırladığı cevap anahtarını yapılandırılmış JSON rubriklerine dönüştürür.
2. **Hibrit OCR Motoru:**
   * **Metin Tespiti (DET):** Standart `ch_PP-OCRv4_det` modeli.
   * **Metin Tanıma (REC) [ÖZGÜN KATKI]:** Türkçe el yazısı için 3500 veriyle özel olarak fine-tune edilmiş SVTR_LCNet modeli.
3. **LLM Onarım (Groq/Gemini):** OCR hatalarını bağlam daraltma ve dinamik sözlükle onarır.
4. **XAI Puanlama:** LLM aracılığıyla gerekçeli (açıklanabilir) bir sonuç tablosu sunar.

---

## 🚀 Kurulum ve Başlangıç

Sistemi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları sırasıyla izleyin.

### Ön Koşullar

* Python 3.10+
* **Poppler:** (PDF işlemleri için) Windows kullanıcıları [buradan](https://github.com/oschwartz10612/poppler-windows/releases/) indirip `PATH` değişkenine eklemelidir. Linux/Mac için: `sudo apt-get install poppler-utils`.

### 1. Repoyu Klonlayın ve Bağımlılıkları Yükleyin

```bash
git clone [https://github.com/KULLANICI_ADINIZ/handwritten-exam-grader-tr.git](https://github.com/KULLANICI_ADINIZ/handwritten-exam-grader-tr.git)
cd handwritten-exam-grader-tr
pip install -r requirements.txt



### 2. Orijinal PaddleOCR Kaynak Kodunu İndirin (Zorunlu)

Sistemin çalışması için orijinal PaddleOCR kütüphanesinin kaynak koduna ihtiyacı vardır. Projenin ana dizinindeyken şu komutu çalıştırarak resmi repoyu klonlayın:

```bash
git clone [https://github.com/PaddlePaddle/PaddleOCR.git](https://github.com/PaddlePaddle/PaddleOCR.git)

```

### 3. Metin Tespiti (DET) Modelini İndirin (Zorunlu)

Türkçe okuyan REC modelimiz repo içinde hazır gelse de, metinleri sayfa üzerinde tespit edecek olan orijinal PP-OCRv4 DET modelini indirmeniz gerekmektedir:

1. [ch_PP-OCRv4_det_infer.tar](https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_det_infer.tar) adresine tıklayarak (veya tarayıcınızın adres çubuğuna yapıştırarak) tespit modelini doğrudan indirin.
2. İndirdiğiniz arşiv dosyasını çıkartın. İçinden çıkan model dosyalarını (`inference.pdmodel`, `inference.pdiparams` vb.) projenin ana dizininde oluşturacağınız `models/det_model` klasörünün **doğrudan içine** taşıyın.
   *(Önemli: Dosyalar iç içe klasörlerde kalmamalıdır. Doğru dosya yolu şu şekilde olmalıdır: `models/det_model/inference.pdmodel`)*

### 4. Çevresel Değişkenleri Ayarlayın (.env)

Proje ana dizinindeki `.env.example` dosyasının adını `.env` olarak değiştirin ve kendi API anahtarlarınızı girin.

---

## ⚡ Hızlı Test (Quick Test)

Sistemi saniyeler içinde test etmek için `assets/` klasöründeki hazır dosyaları kullanabilirsiniz:

1. Arayüzü başlatın: `python src/gradio_app.py`
2. **Sekme 1:** `assets/cevap_anahtari.pdf` dosyasını yükleyip JSON rubrik oluşturun.
3. **Sekme 3:** Puanlama için `assets/ogrenci_kagidi.pdf` dosyasını verin ve "Puanla" butonuna basarak süreci canlı izleyin.

*(İsteğe bağlı: Kendi konularınızda sınav üretmek için `sentetik/main.py` dosyasını kullanabilirsiniz).*

---

## 📂 Klasör Yapısı

```text
handwritten-exam-grader-tr/
├── assets/               # Hızlı test dosyaları(öğrenci sınav kağıdı+cevap anahtarı)
├── best_model/           # Model eğitim logları ve kanıtları
├── models/
│   └── det_model/        # [SİZİN İNDİRECEĞİNİZ] PP-OCRv4 detection modeli
├── PaddleOCR/            # [SİZİN KLONLAYACAĞINIZ] Orijinal kaynak kod
├── rec_inf_model/        # [ÖZGÜN KATKI] Fine-tune edilmiş Türkçe REC modeli
├── sentetik/             # Sınav veri üreteci
├── src/                  # Kaynak Kodlar (Gradio, Pipeline vb.)
├── turkish_dict.txt      # Özel OCR sözlüğü
└── ...

```

---

```

```
