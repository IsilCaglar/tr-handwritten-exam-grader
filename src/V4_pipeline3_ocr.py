"""
V3_pipeline3_ocr.py
===================
Pipeline 3 — Öğrenci Kağıdı OCR  (v3)

V2'den farklar:
    1. ogrenci_adi_cikar → LLM kaldırıldı, regex + heuristik
    2. _blok_temizle_llm → 4 katmanlı strict prompt
         Katman 1: Çerçeveleme  — OCR görevi, bilgi tamamlama değil
         Katman 2: Karar ağacı  — sözlük eşleşmesi VEYA net karakter hatası → düzelt, ikisi yoksa [?]
         Katman 3: JSON zorlaması — her zaman JSON, atlananlar alanı zorunlu
         Katman 4: Kelime sayısı güvenlik ağı — %30 fazlaysa ham metni döndür
    3. Groq API çağrısı: 3 (v1) → 2 (v2) → 1 (v3)

Akış:
    öğrenci_kağıdı.pdf
        → pdf2image (300 DPI) → PNG
        → PaddleOCR (ch_PP-OCRv4 det + fine-tuned rec) → ham metin
        → Regex → soru bloklarına böl
        → Blok başına Groq LLM (strict JSON) + konu sözlüğü → temiz cevap dict
        → Regex → öğrenci adı çıkar (LLM yok)

Kullanım:
    from V3_pipeline3_ocr import ocr_pipeline
    sonuc = ocr_pipeline("ogrenci_kagidi.pdf", soru_sayisi=2,
                         cevap_anahtari_yolu="cevap_anahtari.json")

Debug modu:
    $env:OCR_DEBUG="1"; python V3_pipeline3_ocr.py mesrutiyet.pdf 2 "...\\cevap_anahtari.json"
"""

import os
import re
import json
import tempfile
import argparse
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()
BASE_DIR = Path(__file__).resolve().parent.parent

# ─────────────────────────────────────────────────────────────
# SABITLER
# ─────────────────────────────────────────────────────────────

POPPLER_PATH   = os.getenv("POPPLER_PATH", str(BASE_DIR / "poppler" / "bin"))
PADDLEOCR_DIR  = os.getenv("PADDLEOCR_DIR", str(BASE_DIR / "PaddleOCR"))
DET_MODEL_PATH = os.getenv("DET_MODEL_PATH", str(BASE_DIR / "models" / "det_model"))
REC_MODEL_PATH = os.getenv("REC_MODEL_PATH", str(BASE_DIR / "rec_inf_model"))
DICT_PATH      = os.getenv("DICT_PATH", str(BASE_DIR / "turkish_dict.txt"))
PDF_DPI        = 300

# Kelime sayısı güvenlik ağı eşiği
KELIME_ARTI_ESIGI = 1.5   # çıktı ham metinden %30'dan fazla büyükse → ham metni döndür


# ─────────────────────────────────────────────────────────────
# ADIM 1 — PDF → PNG
# ─────────────────────────────────────────────────────────────

def pdf_to_png(pdf_path: str, tmp_dir: str) -> list:
    from pdf2image import convert_from_path
    sayfalar = convert_from_path(
        pdf_path, dpi=PDF_DPI, poppler_path=POPPLER_PATH, fmt="png",
    )
    png_yollari = []
    for i, sayfa in enumerate(sayfalar):
        yol = str(Path(tmp_dir) / f"sayfa_{i+1:02d}.png")
        sayfa.save(yol, "PNG")
        png_yollari.append(yol)
    return png_yollari


# ─────────────────────────────────────────────────────────────
# ADIM 2 — PaddleOCR
# ─────────────────────────────────────────────────────────────

def paddleocr_yukle():
    """
    TextSystem'i argparse.Namespace ile yükler.
    parse_args() kullanmaz — sys.argv çakışması yok.
    oneDNN disable — PIR format modeliyle uyumsuzluk var.
    """
    os.environ["FLAGS_use_mkldnn"] = "0"

    import sys
    sys.path.insert(0, PADDLEOCR_DIR)
    from tools.infer.predict_system import TextSystem

    args = argparse.Namespace(
        # ── Detection ────────────────────────────────────────
        det_model_dir       = DET_MODEL_PATH,
        det_algorithm       = "DB",
        det_limit_side_len  = 960,
        det_limit_type      = "max",
        det_db_thresh       = 0.3,
        det_db_box_thresh   = 0.6,
        det_db_unclip_ratio = 1.5,
        det_db_score_mode   = "fast",
        det_box_type        = "quad",
        use_dilation        = False,
        # ── Recognition ──────────────────────────────────────
        rec_model_dir       = REC_MODEL_PATH,
        rec_char_dict_path  = DICT_PATH,
        rec_algorithm       = "SVTR_LCNet",
        rec_image_shape     = "3,48,256",
        rec_image_inverse   = False,
        rec_batch_num       = 6,
        max_text_length     = 80,
        use_space_char      = True,
        drop_score          = 0.5,
        # ── Classification ───────────────────────────────────
        use_angle_cls       = False,
        cls_model_dir       = None,
        cls_image_shape     = "3,48,192",
        cls_batch_num       = 6,
        cls_thresh          = 0.9,
        label_list          = ["0", "180"],
        # ── Hardware ─────────────────────────────────────────
        use_gpu             = False,
        gpu_id              = 0,
        gpu_mem             = 500,
        use_xpu             = False,
        use_npu             = False,
        use_mlu             = False,
        use_gcu             = False,
        # ── Inference engine ─────────────────────────────────
        ir_optim            = True,
        use_tensorrt        = False,
        min_subgraph_size   = 15,
        precision           = "fp32",
        enable_mkldnn       = False,
        cpu_threads         = 10,
        use_onnx            = False,
        use_pdserving       = False,
        warmup              = False,
        # ── Output / misc ────────────────────────────────────
        show_log            = False,
        benchmark           = False,
        save_log_path       = "./log_output/",
        draw_img_save_dir   = "./inference_results",
        save_crop_res       = False,
        crop_res_save_dir   = "./output",
        return_word_box     = False,
        use_mp              = False,
        total_process_num   = 1,
        process_id          = 0,
        page_num            = 0,
        max_batch_size      = 10,
        vis_font_path       = "./doc/fonts/simfang.ttf",
        e2e_algorithm       = "PGNet",
        e2e_model_dir       = None,
    )
    return TextSystem(args)


_ocr_instance = None

def ocr_al():
    global _ocr_instance
    if _ocr_instance is None:
        print("🔄 PaddleOCR yükleniyor...")
        _ocr_instance = paddleocr_yukle()
        print("✅ PaddleOCR hazır.")
    return _ocr_instance


def png_den_ham_metin(png_yolu: str) -> str:
    import cv2
    ocr = ocr_al()
    img = cv2.imread(png_yolu)
    dt_boxes, rec_res, _ = ocr(img)
    satirlar = []
    if rec_res:
        for metin, skor in rec_res:
            if skor > 0.3:
                satirlar.append(metin)
    return "\n".join(satirlar)


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Cevap Anahtarından Konu Sözlüğü Üret
# ─────────────────────────────────────────────────────────────

def sozluk_uret(cevap_anahtari_yolu: str) -> str:
    """
    cevap_anahtari.json içindeki tüm metinlerden kelime listesi üretir.
    V2 ile aynı mantık:
    - Sayılar çıkarılır
    - Büyük harfli: kesinlikle al + kök üret
    - Küçük harfli 6+ karakter: al (partili, anayasal...)
    - Küçük harfli 5-: atla (gürültü)
    - Kelimeler shuffle edilir (LLM cümle kurmasın)
    """
    import random
    import string

    if not cevap_anahtari_yolu or not os.path.exists(cevap_anahtari_yolu):
        return ""

    with open(cevap_anahtari_yolu, encoding="utf-8") as f:
        anahtar = json.load(f)

    metinler = [anahtar.get("konu", "")]
    for soru in anahtar.get("sorular", []):
        metinler.append(soru.get("soru", ""))
        metinler.append(soru.get("model_cevap", ""))

    def kok_cikar(kelime: str) -> list:
        ekler = [
            "lerin", "ların", "lere", "lara", "lerle", "larla",
            "lerden", "lardan", "lerde", "larda",
            "ler", "lar", "nin", "nın", "nun", "nün",
            "nde", "nda", "nden", "ndan",
            "den", "dan", "ten", "tan",
            "de", "da", "te", "ta",
            "ye", "ya", "ne", "na",
            "yi", "yı", "yu", "yü",
            "in", "ın", "un", "ün",
            "li", "lı", "lu", "lü",
            "ci", "cı", "cu", "cü", "çi", "çı", "çu", "çü",
            "si", "sı", "su", "sü",
            "ki", "ği", "gi",
            "miş", "mış", "muş", "müş",
            "mesi", "ması",
            "ile", "yle", "yla",
            "'nin", "'nın", "'nun", "'nün",
            "'nde", "'nda", "'ne", "'na",
            "'den", "'dan",
        ]
        temiz = kelime.strip("'\"''""")
        kokler = []
        for ek in ekler:
            if temiz.lower().endswith(ek) and len(temiz) - len(ek) >= 4:
                kok = temiz[: len(temiz) - len(ek)]
                kokler.append(kok)
        return kokler

    kelimeler = set()
    for metin in metinler:
        for kelime in metin.split():
            kelime = kelime.strip(string.punctuation + chr(8220)+chr(8221)+chr(8216)+chr(8217))
            if re.search(r"\d", kelime):
                continue
            if len(kelime) < 4:
                continue
            temiz_k = kelime.replace("'","").replace("'","")
            ilk_harf = temiz_k[0] if temiz_k else ""
            buyuk_mi = ilk_harf.isupper()
            if not buyuk_mi and len(kelime) < 6:
                continue
            kelimeler.add(kelime)
            # Küçük harf versiyonu
            kelimeler.add(kelime.lower())
            if buyuk_mi:
                for kok in kok_cikar(kelime):
                    if any(c in kok for c in ["'","'","'"]):
                        continue
                    if len(kok) < 5:
                        continue
                    kelimeler.add(kok)

    # ── OCR varyant üretimi ────────────────────────────────────
    # PaddleOCR Türkçe karakterleri sık karıştırır.
    # Her kelime için olası OCR bozuk versiyonlarını da ekle —
    # Groq sözlükte görünce Koşul B'yi daha kolay tetikler.
    _TR_TO_ASCII = str.maketrans("İIŞŞÇÇĞĞÜÜÖÖışçğüö", "IISsCCGGUUOOiscguo")
    _varyantlar = set()
    for kelime in list(kelimeler):
        if len(kelime) < 5:
            continue
        # Türkçe → ASCII (İ→I, ş→s vb.) — OCR'ın ürettiği en yaygın bozulma
        ascii_v = kelime.translate(_TR_TO_ASCII)
        if ascii_v != kelime:
            _varyantlar.add(ascii_v)
            _varyantlar.add(ascii_v.lower())
        # Sadece ilk harf büyük versiyon (Ittihat)
        if kelime and len(kelime) > 1:
            ilk_buyuk = kelime[0].upper() + kelime[1:].lower()
            _varyantlar.add(ilk_buyuk)
    kelimeler.update(_varyantlar)

    liste = list(kelimeler)
    random.shuffle(liste)

    if os.getenv("OCR_DEBUG"):
        print(f"   [SÖZLÜK] {len(liste)} kelime:")
        for satir in [liste[i:i+8] for i in range(0, len(liste), 8)]:
            print(f"     {', '.join(satir)}")

    return ", ".join(liste)


# ─────────────────────────────────────────────────────────────
# ADIM 3 — Öğrenci Adı Çıkar (LLM YOK — regex + heuristik)
# ─────────────────────────────────────────────────────────────

# Türkçe karakterleri ASCII'ye normalize et — karşılaştırmalarda kullanılır
# ı→i, ş→s, ç→c, ğ→g, ü→u, ö→o (büyük/küçük harf fark etmez)
_TR_TABLO = str.maketrans("ışçğüöıŞÇĞÜÖİ", "iscguoisCGUOI")

def _normalize(s: str) -> str:
    return s.translate(_TR_TABLO).lower()


# Ham metinde başlık olarak sık görülen kelimeler — normalize edilmiş halde
_BASLIK_KELIMELERI = {
    "tc", "t.c", "t.c.",
    "ornek",                          # örnek → ornek
    "universite", "universitesi",     # üniversite → universite
    "fakulte", "fakultesi",           # fakülte → fakulte
    "tarih", "tarini", "tarihi",
    "ders", "dersi",
    "sinav",                          # sınav → sinav
    "konu", "konui", "konusu",
    "numara", "numarai", "numarasi",  # numarası → numarasi
    "sure",                           # süre → sure
    "puan", "toplam",
    "dakika", "dakka",
    "soru", "sayisi",                 # sayısı → sayisi
    "onversite", "onversitesi",       # OCR bozuk okumaları
}

def ogrenci_adi_cikar(ham_metin: str) -> str:
    """
    Ham OCR metninden öğrenci adını çıkarır.
    LLM kullanmaz — regex + heuristik.

    Strateji:
    - İlk 15 satırı tara
    - Soru bloğu başlayınca dur
    - Sayı içeren satırları atla (numara, tarih, puan)
    - Satırdaki HERHANGİ bir kelime başlık listesindeyse satırı atla
    - 1-3 kelimeli, her kelimesi büyük harfle başlayan satırları al
    - İki ardışık satır bulununca birleştir ve dur
    """
    satirlar = [s.strip() for s in ham_metin.split("\n") if s.strip()]
    isim_parcalari = []

    for satir in satirlar[:15]:
        # Soru bloğuna girdik mi? Dur.
        if re.match(r"(?i)^soru\s*\d", satir):
            break

        kelimeler = satir.split()
        if not kelimeler:
            continue

        # Sayı içeriyor mu? (numara, tarih, puan satırları) → atla
        if re.search(r"\d", satir):
            continue

        # Satırdaki herhangi bir kelime başlık listesindeyse → atla
        # _normalize ile Türkçe ı/i, ş/s vb. farkı kapanır
        kelime_normalize = {_normalize(k.rstrip(".:,;")) for k in kelimeler}
        if kelime_normalize & _BASLIK_KELIMELERI:
            if os.getenv("OCR_DEBUG"):
                print(f"   [AD] Başlık satırı atlandı: '{satir}'")
            continue

        # 1-3 kelime, hepsi büyük harfle başlıyor mu?
        if 1 <= len(kelimeler) <= 3 and all(k[0].isupper() for k in kelimeler if k):
            isim_parcalari.append(satir)
            if os.getenv("OCR_DEBUG"):
                print(f"   [AD] İsim parçası bulundu: '{satir}'")
            # İki parça yeterli (ad + soyad ayrı satırlarda olabilir)
            if len(isim_parcalari) >= 2:
                break

    sonuc = " ".join(isim_parcalari).strip()
    if os.getenv("OCR_DEBUG"):
        print(f"   [AD] Ham birleştirme: '{sonuc}'")
    return sonuc


# ─────────────────────────────────────────────────────────────
# ADIM 4 — Cevapları Soru Bazlı Parçala + Blok LLM Temizle
# ─────────────────────────────────────────────────────────────

def _ham_metni_bloklara_bol(ham_metin: str, soru_sayisi: int) -> dict:
    """
    Ham metni regex ile soru bloklarına böler.
    V2 ile aynı mantık — değişiklik yok.
    """
    bloklar = {str(i): "" for i in range(1, soru_sayisi + 1)}
    pattern = re.compile(r"(?:soru\s*)?(\d+)\s*[\s\)\-\.\:]", re.IGNORECASE)

    eslesler = []
    for m in pattern.finditer(ham_metin):
        no = int(m.group(1))
        if 1 <= no <= soru_sayisi:
            eslesler.append((str(no), m.start(), m.end()))

    # Tekrar eden eşleşmeleri temizle
    seen = set()
    temiz_eslesler = []
    for no, start, end in eslesler:
        if no not in seen:
            seen.add(no)
            temiz_eslesler.append((no, start, end))

    for idx, (no, start, end) in enumerate(temiz_eslesler):
        sonraki_start = temiz_eslesler[idx + 1][1] if idx + 1 < len(temiz_eslesler) else len(ham_metin)
        blok_ham = ham_metin[end:sonraki_start].strip()
        satirlar = blok_ham.split("\n")

        temiz_satirlar = []
        atla = True
        for satir in satirlar:
            satir_s = satir.strip()
            if not satir_s:
                continue
            if atla:
                if re.search(r"\d.*puan|puan.*\d", satir_s, re.IGNORECASE):
                    continue
                if len(satir_s) > 35 and any(
                    k in satir_s.lower() for k in
                    ["açık", "tanımla", "etkili", "faktör", "olay", "ilan", "şekil", "belirt"]
                ):
                    continue
                atla = False
            temiz_satirlar.append(satir_s)

        bloklar[no] = "\n".join(temiz_satirlar)

    return bloklar


def _sozluk_seti(sozluk: str) -> set:
    """
    Virgülle ayrılmış sözlük stringini normalize edilmiş kelime setine çevirir.
    Karşılaştırmada kullanılır.
    """
    return {_normalize(k.strip()) for k in sozluk.split(",") if k.strip()}


def _satir_anlamsiz_mi(satir: str, sozluk_set: set) -> bool:
    """
    Bir satırın tamamının anlamsız/okunamaz olup olmadığına karar verir.

    Kural:
    - Sayı + kelime kombinasyonu içeriyorsa (tarih/sıra satırı) → her zaman True
      (LLM sayı yanındaki kelimeyi uydurmaya meyilli, pre-processing'e bırak)
    - Satırdaki her kelime için şunu kontrol et:
        * Sözlükteki herhangi bir kelimeyle normalize karakter örtüşmesi var mı?
          Kısa kelimeler (≤5 kar) için eşik=3, uzun kelimeler için eşik=4
        * Türkçe yaygın kelime mi? (ek soyma sonrası)
    - Hiçbir kelime bu testi geçemiyorsa → satır anlamsız → True döner
    - En az bir kelime geçiyorsa → False (satırı LLM'e bırak)
    """
    if not satir.strip():
        return False

    satir_s = satir.strip()

    # Sayı + kelime kombinasyonu → pre-processing'e bırak
    # Örnek: "3  elevl", "31 Mart" gibi satırlar
    # Sayı varsa ve yanında anlamsız kelime varsa LLM uydurur — direkt [?]
    kelimeler_ham = satir_s.split()
    sayi_var = any(re.search(r"\d", k) for k in kelimeler_ham)
    kelime_var = any(not re.search(r"\d", k) for k in kelimeler_ham)
    if sayi_var and kelime_var:
        # Yanındaki kelime sözlükte açıkça varsa düzeltmeye bırak (örn: "3 Mart")
        # Yoksa anlamsız say
        kelime_kismi = [k for k in kelimeler_ham if not re.search(r"\d", k)]
        for k in kelime_kismi:
            k_norm = _normalize(k)
            for sozluk_k in sozluk_set:
                ortak = sum(min(k_norm.count(c), sozluk_k.count(c)) for c in set(k_norm))
                if ortak >= 4 and abs(len(k_norm) - len(sozluk_k)) <= 2:
                    return False  # "3 Mart" gibi net eşleşme — LLM'e bırak
        return True  # Sayı + anlamsız kelime → [?]

    kelimeler = satir_s.split()

    for kelime in kelimeler:
        k_norm = _normalize(kelime)

        # Tek karakter — atla
        if len(k_norm) <= 1:
            continue

        # Kısa kelimeler için daha düşük eşik (tepk, çu gibi)
        esik_k = 3 if len(k_norm) <= 5 else 4

        # Sözlükteki herhangi bir kelimeyle yeterli karakter örtüşmesi var mı?
        for sozluk_k in sozluk_set:
            if len(sozluk_k) < 3:
                continue
            ortak = sum(
                min(k_norm.count(c), sozluk_k.count(c))
                for c in set(k_norm)
            )
            if ortak >= esik_k:
                return False  # Kurtarılabilir kelime var

        # Türkçe ek soyma: kalan kısım sözlükte var mı?
        for ek_uzunluk in range(1, min(4, len(k_norm))):
            kok = k_norm[:-ek_uzunluk]
            if len(kok) >= 4 and any(kok in s for s in sozluk_set):
                return False

    # Hiçbir kelime testi geçemedi
    return True


def _blok_on_isle(ham_blok: str, sozluk: str) -> tuple[str, list]:
    """
    Blok LLM'e gitmeden önce satır bazlı pre-processing uygular.

    - Anlamsız satırları [?] ile değiştirir
    - Değiştirilen satırların listesini döner (debug için)

    Döner: (on_islenmis_blok, degistirilen_satirlar)
    """
    if not sozluk:
        return ham_blok, []

    sozluk_set   = _sozluk_seti(sozluk)
    satirlar     = ham_blok.split("\n")
    yeni_satirlar = []
    degistirilen  = []

    for satir in satirlar:
        if _satir_anlamsiz_mi(satir, sozluk_set):
            yeni_satirlar.append("[?]")
            degistirilen.append(satir.strip())
        else:
            yeni_satirlar.append(satir)

    return "\n".join(yeni_satirlar), degistirilen


def _blok_temizle_llm(ham_blok: str, soru_no: int, client, sozluk: str = "", api: str = "groq") -> tuple[str, list]:
    """
    Tek bir soru bloğunu önce pre-processing, sonra LLM ile temizler.
    api: "groq" veya "gemini"
    """
    if not ham_blok.strip():
        return "", []

    # ── PRE-PROCESSING ─────────────────────────────────────────
    on_islenmis_blok, degistirilen_satirlar = _blok_on_isle(ham_blok, sozluk)
    if degistirilen_satirlar and os.getenv("OCR_DEBUG"):
        print(f"   [PRE] Soru {soru_no} anlamsız satırlar → [?]: {degistirilen_satirlar}")

    sozluk_satiri = ""
    if sozluk:
        sozluk_satiri = f"""
KONU SÖZLÜĞÜ (bu sınavda geçebilecek terimler):
{sozluk}
"""

def _prompt_groq(sozluk_satiri: str, on_islenmis_blok: str, soru_no: int) -> str:
    return f"""Bu bir OCR düzeltme görevidir — bilgi tamamlama veya tarih sorusu cevaplama görevi DEĞİLDİR.
Öğrencinin yazmadığı hiçbir kelime çıktıya GİREMEZ.
Yanlış düzeltme, hiç düzeltmemekten çok daha kötüdür.
{sozluk_satiri}
── DÜZELTME KURALLARI ──
Bir kelimeyi düzeltmek için şu koşullardan EN AZ BİRİ sağlanmalıdır:
  KOŞUL A: Türkçe karakter hatası açıkça görünüyor
            (I/İ, s/ş, c/ç, g/ğ, u/ü, o/ö karışıklığı, bitişik kelime, satır kırığı)
  KOŞUL B: Konu sözlüğündeki bir kelimeyle belirgin benzerlik var
            (en az 2/3 karakteri örtüşüyor, uzunluk benzer)

Koşulların HİÇBİRİ sağlanmıyorsa → kelimeyi [?] olarak bırak, ASLA tahmin etme.
Ardışık birden fazla okunamayan kelime varsa → tüm grubu tek [?] olarak işaretle.
Karar birimi satırdır: hiçbir kelime Koşul A veya B'yi sağlamıyorsa → satırın tamamını tek [?] yap.
Sayı + kelime kombinasyonlarında kelime kısmı sözlükte net karşılık bulamazsa → tüm ifadeyi [?] bırak.
Sözlükteki kelimeleri cevaba EKLEME — sadece bozuk kelimeleri düzeltmek için ipucu olarak kullan.

── ÇIKTI FORMATI (sadece JSON, başka hiçbir şey yazma) ──
{{
  "cevap": "<düzeltilmiş metin, okunamayan yerler [?] ile>",
  "degistirilenler": ["ham_kelime → düzeltme", ...],
  "atlananlar": ["okunamayan_kelime", ...],
  "belirsiz": [
    {{"kelime": "<ham_kelime>", "skor": 0.0, "tahmin": "<en iyi tahmin veya null>"}}
  ]
}}

Güven skoru: 1.0=kesin, 0.7=muhtemel, 0.4=belirsiz, 0.1=okunamıyor
Emin olduklarını "degistirilenler"e, emin olmadıklarını "belirsiz"e koy.

── OCR METNİ (Soru {soru_no}) ──
{on_islenmis_blok}"""


def _prompt_gemini(sozluk_satiri: str, on_islenmis_blok: str, soru_no: int) -> str:
    """
    Gemini için ayrı prompt:
    - Koşul B'de büyük/küçük harf ve Türkçe karakter farklarını görmezden gel
    - Daha açıklayıcı sözlük eşleşme talimatı
    - Satır yapısını koru talimatı eklendi
    """
    return f"""Bu bir OCR düzeltme görevidir — bilgi tamamlama veya tarih sorusu cevaplama görevi DEĞİLDİR.
Öğrencinin yazmadığı hiçbir kelime çıktıya GİREMEZ.
Yanlış düzeltme, hiç düzeltmemekten çok daha kötüdür.
{sozluk_satiri}
── SÖZLÜK KULLANIMI ──
Sözlükteki kelimelerle karşılaştırma yaparken:
  • Büyük/küçük harf farklarını görmezden gel (İttihat = ittihat = ITTIHAT)
  • Türkçe karakter farklarını görmezden gel (s=ş, c=ç, g=ğ, u=ü, o=ö, i=ı=İ=I)
  • OCR'dan gelen kelimede bu farklardan herhangi biri varsa → Koşul B sağlanmış sayılır

── DÜZELTME KURALLARI ──
Bir kelimeyi düzeltmek için şu koşullardan EN AZ BİRİ sağlanmalıdır:
  KOŞUL A: Türkçe karakter hatası açıkça görünüyor
            (I/İ, s/ş, c/ç, g/ğ, u/ü, o/ö karışıklığı, bitişik kelime, satır kırığı)
  KOŞUL B: Konu sözlüğündeki bir kelimeyle belirgin benzerlik var —
            büyük/küçük harf ve Türkçe karakter farklarını görmezden sayarak
            en az 2/3 karakteri örtüşüyor ve uzunluk benzer

Koşulların HİÇBİRİ sağlanmıyorsa → kelimeyi [?] olarak bırak, ASLA tahmin etme.
Ardışık birden fazla okunamayan kelime varsa → tüm grubu tek [?] olarak işaretle.
Karar birimi satırdır: hiçbir kelime Koşul A veya B'yi sağlamıyorsa → satırın tamamını tek [?] yap.
Sayı + kelime kombinasyonlarında kelime kısmı sözlükte net karşılık bulamazsa → tüm ifadeyi [?] bırak.
Sözlükteki kelimeleri cevaba EKLEME — sadece bozuk kelimeleri düzeltmek için ipucu olarak kullan.
Orijinal metnin satır yapısını koru — her satır ayrı satır olarak kalmalı.

── ÇIKTI FORMATI (sadece JSON, başka hiçbir şey yazma) ──
{{
  "cevap": "<düzeltilmiş metin, okunamayan yerler [?] ile, satır yapısı korunmuş>",
  "degistirilenler": ["ham_kelime → düzeltme", ...],
  "atlananlar": ["okunamayan_kelime", ...],
  "belirsiz": [
    {{"kelime": "<ham_kelime>", "skor": 0.0, "tahmin": "<en iyi tahmin veya null>"}}
  ]
}}

Güven skoru: 1.0=kesin, 0.7=muhtemel, 0.4=belirsiz, 0.1=okunamıyor
Emin olduklarını "degistirilenler"e, emin olmadıklarını "belirsiz"e koy.

── OCR METNİ (Soru {soru_no}) ──
{on_islenmis_blok}"""


def _blok_temizle_llm(ham_blok: str, soru_no: int, client, sozluk: str = "", api: str = "groq") -> tuple[str, list]:
    """
    Tek bir soru bloğunu önce pre-processing, sonra LLM ile temizler.
    api: "groq" veya "gemini"
    """
    if not ham_blok.strip():
        return "", []

    # ── PRE-PROCESSING ─────────────────────────────────────────
    on_islenmis_blok, degistirilen_satirlar = _blok_on_isle(ham_blok, sozluk)
    if degistirilen_satirlar and os.getenv("OCR_DEBUG"):
        print(f"   [PRE] Soru {soru_no} anlamsız satırlar → [?]: {degistirilen_satirlar}")

    sozluk_satiri = ""
    if sozluk:
        sozluk_satiri = f"""
KONU SÖZLÜĞÜ (bu sınavda geçebilecek terimler — büyük/küçük harf ve Türkçe karakter farklarını görmezden sayarak eşleştir):
{sozluk}
"""

    debug_mod = os.getenv("OCR_DEBUG")

    # ── API çağrısı ────────────────────────────────────────────
    if api == "gemini":
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY bulunamadı.")
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            "gemini-2.5-flash",
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                top_p=0.95,
                top_k=40,
                max_output_tokens=800,
            ),
        )
        prompt = _prompt_gemini(sozluk_satiri, on_islenmis_blok, soru_no)
        ham_yanit = model.generate_content(prompt).text.strip()
        if debug_mod:
            print(f"   [DEBUG Gemini] Soru {soru_no} ham yanıt: {repr(ham_yanit[:200])}")
    else:
        # groq (default)
        max_tok = 800 if debug_mod else 600
        prompt = _prompt_groq(sozluk_satiri, on_islenmis_blok, soru_no)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            seed=42,
            max_tokens=max_tok,
        )
        ham_yanit = response.choices[0].message.content.strip()

    # JSON parse
    try:
        temiz = re.sub(r"```json|```", "", ham_yanit).strip()
        parsed = json.loads(temiz)
    except Exception:
        if os.getenv("OCR_DEBUG"):
            print(f"   [DEBUG] Soru {soru_no} JSON parse başarısız, on_islenmis blok döndürülüyor")
        return on_islenmis_blok, []

    cevap_metni     = parsed.get("cevap", "").strip()
    degistirilenler = parsed.get("degistirilenler", [])
    atlananlar      = parsed.get("atlananlar", [])
    belirsizler     = parsed.get("belirsiz", [])

    # ── KATMAN 4: Kelime sayısı güvenlik ağı ──────────────────
    # Baseline olarak on_islenmis_blok kullan — [?] satırlar zaten sayıldı
    ham_kelime_sayisi   = len(on_islenmis_blok.split())
    cikti_kelime_sayisi = len(cevap_metni.split())

    if ham_kelime_sayisi > 0 and cikti_kelime_sayisi > ham_kelime_sayisi * KELIME_ARTI_ESIGI:
        print(f"   ⚠️  Soru {soru_no} güvenlik ağı devreye girdi: "
              f"ham={ham_kelime_sayisi} kelime → çıktı={cikti_kelime_sayisi} kelime "
              f"(%{int(cikti_kelime_sayisi/ham_kelime_sayisi*100-100)} fazla). "
              f"On_islenmis blok döndürülüyor.")
        return on_islenmis_blok, []

    # ── Debug / normal mod çıktısı ─────────────────────────────
    if debug_mod:
        print(f"   [DEBUG] Soru {soru_no} değiştirilenler : {degistirilenler}")
        if atlananlar:
            print(f"   [DEBUG] Soru {soru_no} atlananlar    : {atlananlar}")
        if belirsizler:
            sirali = sorted(belirsizler, key=lambda x: x.get("skor", 0))
            for b in sirali:
                skor   = b.get("skor", 0)
                sembol = "🔴" if skor < 0.3 else "🟡" if skor < 0.7 else "🟢"
                tahmin = b.get("tahmin") or "null"
                print(f"   [DEBUG]   {sembol} '{b.get('kelime')}' → '{tahmin}' (güven: {skor})")
    else:
        # Normal modda genel güven göstergesi + belirsiz sayısı
        dusuk_guven = [b for b in belirsizler if b.get("skor", 0) < 0.7]
        oran = cikti_kelime_sayisi / ham_kelime_sayisi if ham_kelime_sayisi > 0 else 1.0
        if dusuk_guven:
            sembol, guven = "🟡", 0.6
            print(f"   {sembol} Soru {soru_no} güven: {guven} "
                  f"({len(dusuk_guven)} belirsiz kelime — öğretmen kontrolü önerilir)")
        elif oran > 1.2:
            sembol, guven = "🟡", 0.6
            print(f"   {sembol} Soru {soru_no} güven: {guven} "
                  f"(ham: {ham_kelime_sayisi} kelime → çıktı: {cikti_kelime_sayisi} kelime)")
        else:
            sembol, guven = "🟢", 0.9
            print(f"   {sembol} Soru {soru_no} güven: {guven}")

    return cevap_metni, belirsizler


def cevap_parcala(ham_metin: str, soru_sayisi: int, sozluk: str = "", api: str = "groq") -> tuple[dict, dict]:
    """
    Ham metni bloklara böl, her bloğu ayrı LLM çağrısıyla temizle.
    api: "groq" veya "gemini"
    """
    bloklar = _ham_metni_bloklara_bol(ham_metin, soru_sayisi)

    # Groq için client oluştur (Gemini'de client yok, direkt API key kullanılır)
    client = None
    if api == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("⚠️  GROQ_API_KEY bulunamadı, ham bloklar döndürülüyor.")
            return bloklar, {}
        from groq import Groq
        client = Groq(api_key=api_key)
    elif api == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            print("⚠️  GEMINI_API_KEY bulunamadı, ham bloklar döndürülüyor.")
            return bloklar, {}

    cevaplar    = {}
    belirsizler = {}
    for no, blok in bloklar.items():
        temiz, b_list = _blok_temizle_llm(blok, int(no), client, sozluk=sozluk, api=api)
        cevaplar[no]    = temiz
        belirsizler[no] = b_list
        print(f"   Soru {no}: {repr(temiz[:60])}...")

    return cevaplar, belirsizler


# ─────────────────────────────────────────────────────────────
# ANA PIPELINE
# ─────────────────────────────────────────────────────────────

def ocr_pipeline(pdf_yolu: str, soru_sayisi: int = 2, cevap_anahtari_yolu: str = "", api: str = "groq") -> dict:
    """
    Tek çağrıyla Pipeline 3 v4'ü çalıştırır.
    api: "groq" veya "gemini" — OCR sonrası LLM düzeltme için kullanılır.
    """
    sonuc = {"ham_metin": "", "temiz_metin": "", "cevaplar": {}, "belirsizler": {}, "ocr_ad": "", "hata": ""}

    try:
        with tempfile.TemporaryDirectory() as tmp:

            print("📄 PDF → PNG dönüştürülüyor...")
            png_yollari = pdf_to_png(pdf_yolu, tmp)
            print(f"   {len(png_yollari)} sayfa.")

            print("🔍 OCR çalışıyor...")
            ham_metin = "\n\n".join(png_den_ham_metin(p) for p in png_yollari)
            sonuc["ham_metin"]   = ham_metin
            sonuc["temiz_metin"] = ham_metin
            print(f"   {len(ham_metin)} karakter ham metin.")
            print("⏭️  Genel onarım atlandı (v4 — blok LLM kullanıyor).")

            print(f"✂️  Cevaplar {soru_sayisi} soruya bölünüyor... (LLM: {api.upper()})")
            sozluk = sozluk_uret(cevap_anahtari_yolu)
            if sozluk:
                print(f"   Sözlük hazır: {len(sozluk.split(','))} kelime.")
            cevaplar, belirsizler = cevap_parcala(ham_metin, soru_sayisi, sozluk=sozluk, api=api)
            sonuc["cevaplar"]    = cevaplar
            sonuc["belirsizler"] = belirsizler
            for no, cevap in cevaplar.items():
                print(f"   Soru {no}: '{cevap[:60].replace(chr(10), ' ')}...'")

            print("👤 Öğrenci adı çıkarılıyor (regex)...")
            ocr_ad = ogrenci_adi_cikar(ham_metin)
            sonuc["ocr_ad"] = ocr_ad
            print(f"   OCR adı (ham ipucu): '{ocr_ad}'")

    except Exception as e:
        sonuc["hata"] = str(e)
        print(f"❌ Pipeline 3 hatası: {e}")

    return sonuc


# ─────────────────────────────────────────────────────────────
# HIZLI TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    pdf                 = sys.argv[1] if len(sys.argv) > 1 else "bos_sinav.pdf"
    soru_sayisi         = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    cevap_anahtari_yolu = sys.argv[3] if len(sys.argv) > 3 else ""

    _argv    = sys.argv[:]
    sys.argv = sys.argv[:1]

    print(f"\n=== Pipeline 3 V3 Test: {pdf} | {soru_sayisi} soru ===\n")
    sonuc = ocr_pipeline(pdf, soru_sayisi=soru_sayisi, cevap_anahtari_yolu=cevap_anahtari_yolu)

    sys.argv = _argv

    print("\n--- HAM METİN ---")
    print(sonuc["ham_metin"][:500])
    print("\n--- CEVAPLAR ---")
    for no, cevap in sonuc["cevaplar"].items():
        print(f"Soru {no}:\n{cevap[:300]}\n")
    print(f"--- OCR ADI (ham ipucu): '{sonuc['ocr_ad']}' ---")
    if sonuc["hata"]:
        print(f"\n❌ HATA: {sonuc['hata']}")