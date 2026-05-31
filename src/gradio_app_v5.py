"""
gradio_app.py
=============
Merkezi Gradio arayüzü.
Şu an aktif:
    - Sekme 1: Cevap Anahtarı JSON Çıkarıcı (Pipeline 2) + Kriter Oluşturucu
    - Sekme 2: OCR Çalıştır (Pipeline 3)
    - Sekme 3: Gözden Geçir + Puanla (Pipeline 4)
    - Sekme 4: Öğrenci Listesi Yönetimi

Çalıştırma:
    python gradio_app.py
"""

import os
import re
import json
from pathlib import Path
from dotenv import load_dotenv
import pdfplumber
import pandas as pd
import gradio as gr
from rapidfuzz import process, fuzz

load_dotenv()
import requests as _requests

from pipeline2_kriter import kriter_uret, kriter_yukle, kriter_kaydet
from pipeline4_puanlama import puanla, sonuc_kaydet

# ─────────────────────────────────────────────────────────────
# SABITLER
# ─────────────────────────────────────────────────────────────

OUTPUT_ROOT       = Path("json_cvp")
OGRENCILER_JSON   = Path("ogrenciler.json")
FUZZY_ESIK        = 90          # ≥ bu skor → otomatik eşleştir

OUTPUT_ROOT.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# OLLAMA ISINMA
# ─────────────────────────────────────────────────────────────

def ollama_isindir():
    try:
        _requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "qwen2.5:latest", "prompt": "merhaba",
                  "stream": False, "keep_alive": "10m"},
            timeout=300,
        )
        print("✅ Ollama modeli RAM'e yüklendi.")
    except Exception as e:
        print(f"⚠️ Ollama ısınma başarısız: {e}")

ollama_isindir()


# ─────────────────────────────────────────────────────────────
# YARDIMCI — PDF'den metin çek
# ─────────────────────────────────────────────────────────────

def pdf_den_metin_cek(pdf_path: str) -> str:
    metin = ""
    with pdfplumber.open(pdf_path) as pdf:
        for sayfa in pdf.pages:
            sayfa_metin = sayfa.extract_text()
            if sayfa_metin:
                metin += sayfa_metin + "\n"
    return metin.strip()


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Klasör adı üret
# ─────────────────────────────────────────────────────────────

def klasor_adi_uret(konu_girdi: str, dosya_adi: str) -> str:
    kaynak = konu_girdi.strip() if konu_girdi.strip() else Path(dosya_adi).stem
    temiz  = re.sub(r"[^\w\s-]", "", kaynak).strip()
    return temiz.replace(" ", "_").lower()


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Mevcut JSON'ları listele
# ─────────────────────────────────────────────────────────────

def json_listesi() -> list[str]:
    return [str(p) for p in OUTPUT_ROOT.rglob("cevap_anahtari.json")]


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Öğrenci listesi CRUD
# ─────────────────────────────────────────────────────────────

def ogrencileri_yukle() -> dict:
    """JSON'dan ham dict döner; yoksa boş şablon."""
    if not OGRENCILER_JSON.exists():
        return {"sinif": "10-A", "ogretmen": "", "ogrenciler": []}
    with open(OGRENCILER_JSON, encoding="utf-8") as f:
        return json.load(f)


def ogrencileri_kaydet(veri: dict) -> None:
    with open(OGRENCILER_JSON, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)


def ogrenci_adlari() -> list[str]:
    """Dropdown için sadece ad listesi."""
    return [o["ad"] for o in ogrencileri_yukle().get("ogrenciler", [])]


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Fuzzy match
# ─────────────────────────────────────────────────────────────

def fuzzy_eslestir(ocr_ad: str) -> tuple[str | None, int]:
    """
    OCR'dan gelen adı listeyle karşılaştırır.
    (eslesen_ad, skor) döner.
    Skor ≥ FUZZY_ESIK → otomatik eşleştir.
    Skor < FUZZY_ESIK → öğretmen onayı gerekli.
    Liste boşsa (None, 0) döner.
    """
    adlar = ogrenci_adlari()
    if not adlar or not ocr_ad.strip():
        return None, 0
    eslesen, skor, _ = process.extractOne(ocr_ad, adlar, scorer=fuzz.WRatio)
    return eslesen, int(skor)


# ─────────────────────────────────────────────────────────────
# LLM — Metinden JSON üret  (Pipeline 2)
# ─────────────────────────────────────────────────────────────

def _prompt_olustur(metin: str) -> str:
    """Ortak prompt şablonu. Metin zaten kesilmiş olarak gelir."""
    return f"""Aşağıdaki metin bir tarih dersi sınav cevap anahtarıdır.
Bu metinden soruları ve model cevapları çıkar.

Sadece aşağıdaki JSON formatında yanıt ver, başka hiçbir şey yazma:
{{
    "konu": "...",
    "sorular": [
        {{
            "no": 1,
            "soru": "...",
            "model_cevap": "...",
            "puan": 33
        }}
    ]
}}

Metin:
{metin}"""


def _cagir_groq(prompt: str, debug: bool) -> str:
    from groq import Groq
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY bulunamadı.")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2048,
    )
    raw = response.choices[0].message.content or ""
    if debug:
        print(f"[DEBUG _cagir_groq] ham yanıt ({len(raw)} kar): {repr(raw[:200])}")
    return raw


def _cagir_gemini(prompt: str, debug: bool) -> str:
    import google.generativeai as genai
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY bulunamadı.")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")
    raw = model.generate_content(prompt).text or ""
    if debug:
        print(f"[DEBUG _cagir_gemini] ham yanıt ({len(raw)} kar): {repr(raw[:200])}")
    return raw


def _cagir_ollama(prompt: str, debug: bool) -> str:
    import requests
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:latest",
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
            "options": {"num_predict": 2048, "temperature": 0.1},
        },
        timeout=300,
    )
    response.raise_for_status()
    raw = response.json()["response"] or ""
    if debug:
        print(f"[DEBUG _cagir_ollama] ham yanıt ({len(raw)} kar): {repr(raw[:200])}")
    return raw


def _parse_raw(raw: str, debug: bool) -> dict:
    """Ham LLM yanıtından JSON dict çıkarır. Başarısızsa JSONDecodeError fırlatır."""
    cleaned = re.sub(r"```json|```", "", raw).strip()
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    if debug:
        print(f"[DEBUG _parse_raw] temizlenmiş ({len(cleaned)} kar): {repr(cleaned[:300])}")
    return json.loads(cleaned)


# Fallback sırası: seçilen API önce, sonra diğerleri sırayla denenir.
_FALLBACK_SIRASI = {
    "groq":   ["groq",   "gemini", "ollama"],
    "gemini": ["gemini", "groq",   "ollama"],
    "ollama": ["ollama", "groq",   "gemini"],
}
_CAGIRILAR = {
    "groq":   _cagir_groq,
    "gemini": _cagir_gemini,
    "ollama": _cagir_ollama,
}


def llm_json_uret(metin: str, api: str) -> tuple[dict, str]:
    """
    Metinden JSON üretir. Seçilen API boş/hatalı dönerse sırayla diğerlerini dener.
    Döner: (parsed_dict, raw_yanit)
    """
    DEBUG = os.getenv("OCR_DEBUG", "0") == "1"

    # ── API normalize ─────────────────────────────────────────
    api_temiz = re.split(r"[—–\-]", api)[0].strip().lower()
    if DEBUG:
        print(f"[DEBUG llm_json_uret] api girdi='{api}' → normalize='{api_temiz}'")

    if api_temiz not in _FALLBACK_SIRASI:
        raise ValueError(
            f"Geçersiz API: '{api_temiz}'. "
            f"Beklenen: 'groq', 'gemini', 'ollama'. Ham değer: '{api}'"
        )

    # ── Metin kesme ───────────────────────────────────────────
    MAX_METIN_KARAKTER = 3000
    if len(metin) > MAX_METIN_KARAKTER:
        metin = metin[:MAX_METIN_KARAKTER]
        if DEBUG:
            print(f"[DEBUG llm_json_uret] Metin kısaltıldı → {MAX_METIN_KARAKTER} kar")

    prompt = _prompt_olustur(metin)
    deneme_sirasi = _FALLBACK_SIRASI[api_temiz]
    hatalar: list[str] = []

    for denenen_api in deneme_sirasi:
        cagir = _CAGIRILAR[denenen_api]
        try:
            if DEBUG:
                print(f"[DEBUG llm_json_uret] Deneniyor: {denenen_api}")
            raw = cagir(prompt, DEBUG)

            if not raw.strip():
                mesaj = f"{denenen_api}: boş yanıt döndü (rate limit veya glitch)"
                if DEBUG:
                    print(f"[DEBUG llm_json_uret] {mesaj}")
                hatalar.append(mesaj)
                continue   # → sonraki API'yi dene

            parsed = _parse_raw(raw, DEBUG)

            # Başarılı — hangi API kullanıldıysa durum mesajına ekle
            if denenen_api != api_temiz:
                print(f"⚠️ Fallback: {api_temiz} başarısız → {denenen_api} kullanıldı")

            return parsed, raw

        except json.JSONDecodeError as e:
            mesaj = f"{denenen_api}: JSON parse hatası — {e}"
            if DEBUG:
                print(f"[DEBUG llm_json_uret] {mesaj}")
            hatalar.append(mesaj)
            # JSON bozuksa aynı API'yi tekrar denemek anlamsız, sonrakine geç

        except Exception as e:
            mesaj = f"{denenen_api}: {type(e).__name__} — {e}"
            if DEBUG:
                print(f"[DEBUG llm_json_uret] {mesaj}")
            hatalar.append(mesaj)
            # API key yoksa veya bağlantı hatası — sonrakini dene

    # Tüm API'ler başarısız
    hata_detay = "\n".join(f"  • {h}" for h in hatalar)
    raise RuntimeError(
        f"Tüm API'ler başarısız oldu:\n{hata_detay}\n"
        f"Çözüm: .env dosyasındaki API key'leri kontrol edin "
        f"veya Ollama'nın çalıştığından emin olun."
    )


# ─────────────────────────────────────────────────────────────
# PIPELINE 2 — Cevap Anahtarı JSON Çıkarıcı
# ─────────────────────────────────────────────────────────────

def cevap_anahtari_isle(pdf_dosya, konu_girdi: str, api_secim: str):
    DEBUG = os.getenv("OCR_DEBUG", "0") == "1"

    if pdf_dosya is None:
        return "❌ Lütfen bir PDF yükleyin."

    raw = ""   # hata mesajında göstermek için — llm_json_uret'ten döner
    try:
        metin = pdf_den_metin_cek(pdf_dosya.name)
        if DEBUG:
            print(f"[DEBUG cevap_anahtari_isle] PDF metni: {len(metin)} karakter")
        if not metin:
            return "❌ PDF'den metin çıkarılamadı. PDF taramalı (görüntü tabanlı) olabilir."

        # llm_json_uret artık (dict, raw_str) tuple döndürüyor
        # Boş/hata durumunda otomatik fallback uygular
        veri, raw  = llm_json_uret(metin, api_secim)
        kullanilan_api = raw  # raw string olduğu için aşağıda sadece veri kullanılır

        klasor_adi = klasor_adi_uret(konu_girdi, pdf_dosya.name)
        klasor     = OUTPUT_ROOT / klasor_adi
        klasor.mkdir(parents=True, exist_ok=True)

        json_yolu  = klasor / "cevap_anahtari.json"
        with open(json_yolu, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)

        soru_sayisi = len(veri.get("sorular", []))
        if DEBUG:
            print(f"[DEBUG cevap_anahtari_isle] Kaydedildi: {json_yolu} ({soru_sayisi} soru)")
        return (
            f"✅ Tamamlandı!\n"
            f"📁 Kaydedilen konum: {json_yolu}\n"
            f"📝 {soru_sayisi} soru çıkarıldı."
        )

    except RuntimeError as e:
        # Tüm fallback API'leri başarısız — llm_json_uret'ten geliyor
        return f"❌ {e}"
    except json.JSONDecodeError as e:
        ham_kisim = repr(raw[:300]) if raw else "(boş)"
        return (
            f"❌ LLM geçerli JSON üretemedi.\n"
            f"Hata: {e}\n"
            f"Ham yanıt (ilk 300 kar): {ham_kisim}"
        )
    except Exception as e:
        import traceback
        detay = traceback.format_exc() if DEBUG else ""
        return f"❌ Hata: {str(e)}\n{detay}".strip()


# ─────────────────────────────────────────────────────────────
# ÖĞRENCI LISTESI — Gradio callback'leri
# ─────────────────────────────────────────────────────────────

def liste_goster():
    """Üst bilgi metni + pandas DataFrame döner (Gradio 6.x uyumlu)."""
    if not OGRENCILER_JSON.exists():
        bilgi = f"❌ `{OGRENCILER_JSON.resolve()}` bulunamadı — dosyayı proje kök dizinine koyun."
        return bilgi, pd.DataFrame(columns=["#", "ID", "Ad"])
    veri  = ogrencileri_yukle()
    liste = veri.get("ogrenciler", [])
    bilgi = (
        f"🏫 Sınıf: {veri.get('sinif','?')}  |  "
        f"👩‍🏫 Öğretmen: {veri.get('ogretmen','?')}  |  "
        f"👤 {len(liste)} öğrenci"
    )
    df = pd.DataFrame(
        [[i + 1, o["id"], o["ad"]] for i, o in enumerate(liste)],
        columns=["#", "ID", "Ad"]
    )
    return bilgi, df

def ogrenci_ekle(ad: str) -> tuple[str, list[list]]:
    """Yeni öğrenci ekle; ID otomatik üretilir."""
    ad = ad.strip()
    if not ad:
        return "❌ Ad boş olamaz.", []

    veri      = ogrencileri_yukle()
    liste     = veri.setdefault("ogrenciler", [])
    mevcut_id = {o["id"] for o in liste}

    # Sıralı ID üret: 001, 002 …
    yeni_id = str(len(liste) + 1).zfill(3)
    while yeni_id in mevcut_id:
        yeni_id = str(int(yeni_id) + 1).zfill(3)

    # Aynı ad zaten var mı?
    if any(o["ad"].lower() == ad.lower() for o in liste):
        return f"⚠️ '{ad}' listede zaten var.", _tablo(liste)

    liste.append({"id": yeni_id, "ad": ad})
    ogrencileri_kaydet(veri)
    return f"✅ '{ad}' eklendi (ID: {yeni_id}).", _tablo(liste)



def _tablo(liste: list[dict]):
    """Gradio 6.x için pandas DataFrame döner."""
    return pd.DataFrame(
        [[i + 1, o["id"], o["ad"]] for i, o in enumerate(liste)],
        columns=["#", "ID", "Ad"]
    )



# ─────────────────────────────────────────────────────────────
# SEKME 2 & 3 — OCR + Gözden Geçir + Puanla callback'leri
# ─────────────────────────────────────────────────────────────

# Sekme 2→3 arası taşınan state
_ocr_state: dict = {}   # ocr_pipeline() sonucu
_pdf_png_yollari: list = []  # PDF sayfa görselleri


def _ocr_guveni_hesapla(ham_metin: str) -> int:
    """
    Ham OCR metninden OCR güven skoru üretir (0-100).
    [?] içeren satır ve kelime oranına göre ceza hesaplanır.
    """
    if not ham_metin.strip():
        return 0
    satirlar = [s for s in ham_metin.split("\n") if s.strip()]
    if not satirlar:
        return 0
    toplam_satir    = len(satirlar)
    belirsiz_satir  = sum(1 for s in satirlar if "[?]" in s)
    kelimeler       = ham_metin.split()
    toplam_kelime   = len(kelimeler) or 1
    belirsiz_kelime = sum(1 for k in kelimeler if "[?]" in k)

    satir_ceza  = (belirsiz_satir  / toplam_satir)  * 60
    kelime_ceza = (belirsiz_kelime / toplam_kelime) * 40
    skor = 100 - satir_ceza - kelime_ceza
    return max(0, min(100, int(skor)))


def _llm_guveni_hesapla(belirsizler: dict) -> int:
    """
    belirsizler dict'inden LLM düzeltme güven skoru üretir (0-100).
    Tüm sorulardaki belirsiz kelimelerin skor ortalaması.
    Belirsiz kelime yoksa 100 döner.
    """
    tum_skorlar = []
    for b_list in belirsizler.values():
        for b in b_list:
            tum_skorlar.append(float(b.get("skor", 1.0)))
    if not tum_skorlar:
        return 100
    return max(0, min(100, int(sum(tum_skorlar) / len(tum_skorlar) * 100)))


def _guven_md(skor: int, etiket: str) -> str:
    """Skoru renkli HTML badge'e çevirir (gr.HTML için)."""
    if skor >= 80:
        renk, sembol = "#22c55e", "🟢"
    elif skor >= 55:
        renk, sembol = "#f59e0b", "🟡"
    else:
        renk, sembol = "#ef4444", "🔴"
    return (
        f"<span style=\'display:inline-block;background:{renk}22;"
        f"border:1.5px solid {renk};border-radius:6px;"
        f"padding:3px 10px;margin:2px 4px;font-size:0.88rem;"
        f"font-weight:600;color:{renk}\'>"
        f"{sembol} {etiket}: %{skor}</span>"
    )


def ocr_calistir(pdf_dosya, json_yolu: str, soru_sayisi: int):
    """
    Adım 1: PDF → OCR → LLM onarım. (LLM: Groq — sabit)
    Döner: (durum, _bos, pdf_gorsel, ogrenci_ad_update, *cevap_textboxlar, gozden_btn_update)
    """
    global _ocr_state, _pdf_png_yollari

    boslar = [""] * 10
    _bos_ad = gr.update(value="", label="Öğrenci Adı")

    if pdf_dosya is None:
        return ["❌ PDF yükleyin.", _bos_ad, None] + boslar + [gr.update(interactive=False)]
    if not json_yolu or not json_yolu.strip():
        return [
            "❌ Cevap anahtarı JSON seçin.\n"
            "ℹ️  Sözlük çıkarımı için gerekli — seçilmezse OCR düzeltme kalitesi düşer.",
            _bos_ad, None
        ] + boslar + [gr.update(interactive=False)]

    try:
        import sys, tempfile
        from pdf2image import convert_from_path

        _argv = sys.argv[:]
        sys.argv = sys.argv[:1]
        from V4_pipeline3_ocr import ocr_pipeline, POPPLER_PATH
        sys.argv = _argv

        n = int(soru_sayisi)
        ocr_sonuc = ocr_pipeline(
            pdf_dosya.name,
            soru_sayisi=n,
            cevap_anahtari_yolu=json_yolu.strip(),
            api="groq",
        )

        if ocr_sonuc.get("hata"):
            return [f"❌ OCR hatası: {ocr_sonuc['hata']}", _bos_ad, None] + boslar + [gr.update(interactive=False)]

        _ocr_state = ocr_sonuc

        # PDF'i PNG'ye çevir (görsel için)
        try:
            sayfalar = convert_from_path(
                pdf_dosya.name, dpi=150,
                poppler_path=POPPLER_PATH, fmt="png"
            )
            tmp = tempfile.mkdtemp()
            _pdf_png_yollari = []
            for i, s in enumerate(sayfalar):
                yol = f"{tmp}/sayfa_{i+1:02d}.png"
                s.save(yol, "PNG")
                _pdf_png_yollari.append(yol)
            ilk_gorsel = _pdf_png_yollari[0] if _pdf_png_yollari else None
        except Exception:
            ilk_gorsel = None

        # Fuzzy match
        ocr_ad = ocr_sonuc.get("ocr_ad", "")
        eslesen, fuzzy_skor = fuzzy_eslestir(ocr_ad)
        if eslesen and fuzzy_skor >= FUZZY_ESIK:
            onerilen_ad = eslesen
            onerilen_ad_label = f"Öğrenci Adı — ✅ {eslesen} (%{fuzzy_skor})"
            ad_notu = f"✅ Listede bulundu: {eslesen}"
        elif eslesen:
            onerilen_ad = eslesen
            onerilen_ad_label = f"Öğrenci Adı — ⚠️ Öneri: {eslesen} (%{fuzzy_skor}) — kontrol edin"
            ad_notu = f"⚠️ Öneri: {eslesen} — kontrol edin"
        else:
            onerilen_ad = ocr_ad
            onerilen_ad_label = f"Öğrenci Adı — listede bulunamadı: {ocr_ad}"
            ad_notu = f"OCR okudu: {ocr_ad} — listede bulunamadı"

        # Cevap alanlarını doldur (belirsiz kelimeleri işaretle)
        cevaplar = ocr_sonuc.get("cevaplar", {})
        belirsizler = ocr_sonuc.get("belirsizler", {})
        cevap_degerler = []
        for i in range(1, 11):
            if i <= n:
                metin = cevaplar.get(str(i), "")
                # belirsiz kelimeleri ⚠️ ile işaretle
                for b in belirsizler.get(str(i), []):
                    tahmin = b.get("tahmin")
                    kelime = b.get("kelime", "")
                    if tahmin and tahmin in metin:
                        metin = metin.replace(tahmin, f"⚠️{tahmin}⚠️", 1)
                cevap_degerler.append(metin)
            else:
                cevap_degerler.append("")

        durum = (
            f"✅ OCR tamamlandı!\n"
            f"{ad_notu}\n"
            f"Ham metin: {len(ocr_sonuc.get('ham_metin',''))} karakter\n"
            f"Sekme 3'e geçip cevapları gözden geçirin, sonra Puanla'ya basın."
        )

        return [durum, ilk_gorsel, gr.update(value=onerilen_ad, label=onerilen_ad_label)] + cevap_degerler + [gr.update(interactive=True)]

    except Exception as e:
        import traceback
        return [f"❌ Hata: {e}\n{traceback.format_exc()[:400]}", None, gr.update(value="", label="Öğrenci Adı")] + boslar + [gr.update(interactive=False)]


def pdf_sayfa_goster(sayfa_no: int):
    """Seçilen sayfanın PNG'sini döner."""
    global _pdf_png_yollari
    idx = int(sayfa_no) - 1
    if 0 <= idx < len(_pdf_png_yollari):
        return _pdf_png_yollari[idx]
    return None


def puanlama_calistir(json_yolu: str, ogrenci_ad: str, *cevap_args):
    """
    Adım 2: Düzenlenmiş cevaplarla puanla.
    cevap_args: 10 adet cevap textbox değeri
    Döner: (durum, tablo_df, sonuc_json_str, kaydet_btn_update)
    """
    global _ocr_state

    if not _ocr_state:
        return "❌ Önce Sekme 2'de OCR çalıştırın.", None, "", gr.update(interactive=False)
    if not json_yolu or not json_yolu.strip():
        return "❌ Cevap anahtarı seçin.", None, "", gr.update(interactive=False)

    try:
        # Öğretmen düzenlemelerini ocr_state'e yansıt
        ocr_sonuc = dict(_ocr_state)
        if ogrenci_ad and ogrenci_ad.strip():
            ocr_sonuc["ocr_ad"] = ogrenci_ad.strip()

        # Textbox'lardan gelen düzenlenmiş cevapları al
        # ⚠️ işaretlerini temizle
        n = len([c for c in cevap_args if c and c.strip()])
        cevaplar_duzenlenmis = {}
        for i, cevap in enumerate(cevap_args, 1):
            if cevap and cevap.strip():
                temiz = cevap.replace("⚠️", "").strip()
                cevaplar_duzenlenmis[str(i)] = temiz

        ocr_sonuc["cevaplar"] = cevaplar_duzenlenmis

        puanlama = puanla(ocr_sonuc, json_yolu.strip())

        if puanlama.get("hata"):
            return f"❌ Puanlama hatası: {puanlama['hata']}", None, "", gr.update(interactive=False)

        satirlar = []
        for s in puanlama["sorular"]:
            satirlar.append([
                f"Soru {s['no']}",
                f"{s['alinan_puan']}/{s['tam_puan']}",
                s["gerekcesi"][:100] + ("..." if len(s["gerekcesi"]) > 100 else ""),
                s["eksikler"][:100] + ("..." if len(s["eksikler"]) > 100 else ""),
            ])
            if s.get("kriter_detay"):
                for k in s["kriter_detay"]:
                    isaret = "✅" if k.get("alinan",0) >= k.get("tam_puan",1) else ("🟡" if k.get("alinan",0) > 0 else "❌")
                    satirlar.append([
                        f"  {isaret} {k.get('kriter','')[:50]}",
                        f"{k.get('alinan',0)}/{k.get('tam_puan',0)}",
                        k.get("aciklama","")[:100],
                        "",
                    ])

        df = pd.DataFrame(satirlar, columns=["Soru / Kriter", "Puan", "Açıklama", "Eksikler"])

        # ── Güven Skorları ────────────────────────────────────────
        belirsizler_state = _ocr_state.get("belirsizler", {})
        ham_metin_state   = _ocr_state.get("ham_metin", "")
        ocr_guven  = _ocr_guveni_hesapla(ham_metin_state)
        llm_guven  = _llm_guveni_hesapla(belirsizler_state)
        genel_guven = int(ocr_guven * 0.4 + llm_guven * 0.6)   # LLM biraz daha ağırlıklı

        guven_html = (
            _guven_md(llm_guven,  "LLM Düzeltme") +
            _guven_md(genel_guven, "Genel Güven")
        )

        durum = (
            f"✅ Puanlama tamamlandı!\n"
            f"👤 Öğrenci: {puanlama['ogrenci_adi']}\n"
            f"⚙️  Mod: {puanlama['puanlama_modu'].upper()}\n"
            f"🏆 Toplam: {puanlama['toplam_puan']} / {puanlama['toplam_tam']}"
        )

        sonuc_str = json.dumps(puanlama, ensure_ascii=False, indent=2)
        return durum, guven_html, df, sonuc_str, gr.update(interactive=True)

    except Exception as e:
        import traceback
        return f"❌ Hata: {e}\n{traceback.format_exc()[:400]}", "", None, "", gr.update(interactive=False)


def puanlama_kaydet(sonuc_json_str: str, tablo_df):
    """
    Öğretmenin tabloda düzenlediği puanları JSON'a yansıtır, sonra kaydeder.
    Sadece "Soru X" satırlarındaki puan sütunu okunur — kriter satırları atlanır.
    """
    if not sonuc_json_str:
        return "❌ Kaydedilecek sonuç yok."
    try:
        sonuc = json.loads(sonuc_json_str)

        # Tablo varsa puanları güncelle
        if tablo_df is not None and hasattr(tablo_df, "iterrows"):
            # Soru satırlarını bul: "Soru 1", "Soru 2" vb.
            soru_satirlari = {}
            for _, row in tablo_df.iterrows():
                etiket = str(row.iloc[0]).strip()
                if re.match(r"^Soru\s+\d+$", etiket):
                    no = re.search(r"\d+", etiket).group(0)
                    puan_str = str(row.iloc[1]).strip()
                    # "25/50" veya "25" formatını destekle
                    puan_no = re.match(r"(\d+)", puan_str)
                    if puan_no:
                        soru_satirlari[no] = int(puan_no.group(1))

            if soru_satirlari:
                toplam = 0
                for s in sonuc.get("sorular", []):
                    no = str(s["no"])
                    if no in soru_satirlari:
                        yeni_puan = soru_satirlari[no]
                        s["alinan_puan"] = yeni_puan
                    toplam += s.get("alinan_puan", 0)
                sonuc["toplam_puan"] = toplam

        yol = sonuc_kaydet(sonuc)
        return f"✅ Kaydedildi: {yol}"
    except Exception as e:
        return f"❌ Kaydetme hatası: {e}"


# ─────────────────────────────────────────────────────────────
# KRİTER — Gradio callback'leri
# ─────────────────────────────────────────────────────────────

# Son JSON çıkarma/seçme işleminin yolunu tutar
_son_cevap_anahtari_yolu: str = ""


def kriter_olustur_isle(json_yolu: str, api_secim: str):
    """
    Verilen cevap_anahtari.json yolu için kriter üretir.
    Döner: (durum_metni, kriter_json_str, onay_btn_update)
    """
    global _son_cevap_anahtari_yolu

    if not json_yolu or not json_yolu.strip():
        return "❌ Önce bir cevap anahtarı JSON seçin veya oluşturun.", "", gr.update(interactive=False)

    try:
        api_temiz = api_secim.split("—")[0].strip().lower()
        sonuc = kriter_uret(json_yolu.strip(), api=api_temiz)

        if sonuc["hata"]:
            return f"❌ Hata: {sonuc['hata']}", "", gr.update(interactive=False)

        _son_cevap_anahtari_yolu = json_yolu.strip()

        kriter_goster = json.dumps(sonuc["sorular"], ensure_ascii=False, indent=2)

        soru_sayisi   = len(sonuc["sorular"])
        kriter_sayisi = sum(len(s["kriterler"]) for s in sonuc["sorular"])

        durum = (
            f"✅ Kriterler oluşturuldu!\n"
            f"📚 Konu: {sonuc['konu']}\n"
            f"📝 {soru_sayisi} soru, toplam {kriter_sayisi} kriter\n"
            f"🤖 API: {api_secim.upper()}\n"
            f"💡 Aşağıdaki JSON'ı düzenleyip \'Onayla ve Kaydet\'e basın."
        )

        return durum, kriter_goster, gr.update(interactive=True)

    except Exception as e:
        return f"❌ Beklenmeyen hata: {e}", "", gr.update(interactive=False)


def kriter_onayla_kaydet(kriter_json_str: str):
    """Öğretmenin düzenlediği JSON'ı doğrular ve kaydeder."""
    global _son_cevap_anahtari_yolu

    if not _son_cevap_anahtari_yolu:
        return "❌ Kaynak yol bulunamadı. Kriter oluşturmayı tekrar deneyin."

    if not kriter_json_str or not kriter_json_str.strip():
        return "❌ Kriter içeriği boş."

    try:
        sorular = json.loads(kriter_json_str)

        if not isinstance(sorular, list):
            return "❌ JSON formatı hatalı — en üst seviye liste olmalı."

        for s in sorular:
            for k in s.get("kriterler", []):
                if not isinstance(k.get("puan"), (int, float)):
                    soru_no = s.get("no", "?")
                    return f"❌ Soru {soru_no} içinde geçersiz puan değeri."

        mevcut = kriter_yukle(_son_cevap_anahtari_yolu) or {}
        mevcut["sorular"] = sorular
        yol = kriter_kaydet(mevcut, _son_cevap_anahtari_yolu)

        toplam_kriter = sum(len(s.get("kriterler", [])) for s in sorular)
        return (
            f"✅ Kriterler kaydedildi!\n"
            f"📁 Konum: {yol}\n"
            f"📝 {len(sorular)} soru, {toplam_kriter} kriter"
        )

    except json.JSONDecodeError as e:
        return f"❌ JSON parse hatası: {e}"
    except Exception as e:
        return f"❌ Kaydetme hatası: {e}"


def json_listesini_guncelle():
    return gr.update(choices=json_listesi())

# ─────────────────────────────────────────────────────────────
# FUZZY MATCH — test callback (Pipeline 2 sekmesinde test)
# ─────────────────────────────────────────────────────────────

def fuzzy_test(ocr_ad: str) -> str:
    """Öğretmen arayüzünde OCR adını test etmek için yardımcı."""
    eslesen, skor = fuzzy_eslestir(ocr_ad)
    if eslesen is None:
        return "⚠️ Öğrenci listesi boş."
    if skor >= FUZZY_ESIK:
        return (
            f"✅ Otomatik eşleştirme: **{eslesen}** (skor: {skor})\n"
            f"Öğretmen onayı gerekmez."
        )
    return (
        f"⚠️ Emin olamadım: **{eslesen}** (skor: {skor})\n"
        f"Öğretmen dropdown'dan doğrulamalı."
    )


# ─────────────────────────────────────────────────────────────
# GRADIO ARAYÜZÜ
# ─────────────────────────────────────────────────────────────

CSS = """
/* ═══════════════════════════════════════════════════════════════
   TEMA: Slate + Amber
   Palet:
     Arka plan   #f8f7f4  kırık beyaz
     Yüzey       #ffffff  bileşen zemini
     Yüzey 2     #f1ede6  hafif krem — hover / ikincil alan
     Kenarlık    #e2d9cc  ılık gri
     Slate       #1c2b3a  başlık, tab bar, koyu metin
     Amber       #d97706  primary buton / vurgu
     Amber hover #b45309  koyu amber
     Metin       #1c2b3a  ana metin
     Metin soluk #6b7a8d  ikincil metin / label
     Hata        #dc2626
     Uyarı       #f59e0b
   ═══════════════════════════════════════════════════════════════ */

:root {
    --c-bg:        #f8f7f4;
    --c-surface:   #ffffff;
    --c-surface2:  #f1ede6;
    --c-border:    #e2d9cc;
    --c-slate:     #1c2b3a;
    --c-amber:     #d97706;
    --c-amber-h:   #b45309;
    --c-text:      #1c2b3a;
    --c-muted:     #6b7a8d;
    --c-error:     #dc2626;
    --c-warn:      #f59e0b;
    --radius:      7px;
    --radius-lg:   11px;
    --shadow-sm:   0 1px 3px rgba(28,43,58,.08);
    --shadow-md:   0 3px 8px rgba(28,43,58,.12);
}

/* ── Genel zemin ─────────────────────────────────────────────── */
body,
.gradio-container,
.gradio-container > .main,
footer { background: var(--c-bg) !important; }

.gradio-container {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    color: var(--c-text) !important;
    max-width: 1200px !important;
}

/* ── Başlık ─────────────────────────────────────────────────── */
.gradio-container h1 {
    color: var(--c-slate) !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px !important;
    padding-bottom: 0.5rem !important;
    margin-bottom: 1.2rem !important;
    border-bottom: 3px solid var(--c-amber) !important;
}

/* ── Alt başlıklar ───────────────────────────────────────────── */
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container h5 {
    color: var(--c-slate) !important;
    margin-top: 0.9rem !important;
    margin-bottom: 0.35rem !important;
}

/* ── Tab bar ─────────────────────────────────────────────────── */
.tab-nav {
    background: var(--c-slate) !important;
    border-bottom: none !important;
    border-radius: var(--radius-lg) var(--radius-lg) 0 0 !important;
    padding: 0 0.5rem !important;
    gap: 2px !important;
}
.tab-nav button {
    color: #a8bbd0 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    padding: 0.6rem 1.1rem !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    transition: color 0.15s, border-color 0.15s !important;
    border-radius: 0 !important;
}
.tab-nav button:hover {
    color: #ffffff !important;
    background: rgba(255,255,255,0.07) !important;
}
.tab-nav button.selected {
    color: #ffffff !important;
    border-bottom: 3px solid var(--c-amber) !important;
    font-weight: 600 !important;
    background: transparent !important;
}

/* ── Tab içerik ──────────────────────────────────────────────── */
.tabitem {
    background: var(--c-bg) !important;
    border: 1px solid var(--c-border) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius-lg) var(--radius-lg) !important;
    padding: 1.4rem !important;
}

/* ── Bileşen blokları (card) ─────────────────────────────────── */
.block,
.gr-box {
    background: var(--c-surface) !important;
    border: 1px solid var(--c-border) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-sm) !important;
}

/* ── Label ───────────────────────────────────────────────────── */
label > span,
.gradio-container label {
    color: var(--c-muted) !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

/* ── Input / Textarea / Dropdown ─────────────────────────────── */
input[type="text"],
input[type="number"],
textarea,
.gradio-container select {
    background: var(--c-surface) !important;
    border: 1.5px solid var(--c-border) !important;
    color: var(--c-text) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}
input[type="text"]:focus,
input[type="number"]:focus,
textarea:focus {
    border-color: var(--c-amber) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(217,119,6,.15) !important;
}
textarea {
    color: var(--c-text) !important;
    font-size: 0.88rem !important;
    line-height: 1.55 !important;
}

/* ── Butonlar — primary (amber) ──────────────────────────────── */
button.primary,
.gr-button-primary {
    background: var(--c-amber) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.2px !important;
    box-shadow: 0 1px 3px rgba(217,119,6,.35) !important;
    transition: background 0.15s, transform 0.1s, box-shadow 0.15s !important;
}
button.primary:hover,
.gr-button-primary:hover {
    background: var(--c-amber-h) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 3px 8px rgba(180,83,9,.35) !important;
}
button.primary:active {
    transform: translateY(0) !important;
}

/* ── Butonlar — secondary ────────────────────────────────────── */
button.secondary,
.gr-button-secondary {
    background: var(--c-surface) !important;
    color: var(--c-slate) !important;
    border: 1.5px solid var(--c-border) !important;
    border-radius: var(--radius) !important;
    font-size: 0.85rem !important;
    transition: background 0.15s, border-color 0.15s !important;
}
button.secondary:hover,
.gr-button-secondary:hover {
    background: var(--c-surface2) !important;
    border-color: #c9bfb2 !important;
}

/* ── Butonlar — stop (sil) ───────────────────────────────────── */
button.stop,
.gr-button-stop {
    background: transparent !important;
    color: var(--c-error) !important;
    border: 1.5px solid #fca5a5 !important;
    border-radius: var(--radius) !important;
    font-size: 0.85rem !important;
    transition: background 0.15s !important;
}
button.stop:hover {
    background: #fef2f2 !important;
    border-color: var(--c-error) !important;
}

/* ── Radio / Checkbox ────────────────────────────────────────── */
fieldset {
    background: var(--c-surface2) !important;
    border: 1.5px solid var(--c-border) !important;
    border-radius: var(--radius) !important;
    padding: 0.6rem 0.75rem !important;
}
.gradio-container input[type="radio"],
.gradio-container input[type="checkbox"] {
    accent-color: var(--c-amber) !important;
}

/* ── Dropdown ────────────────────────────────────────────────── */
.gradio-container .dropdown-arrow,
.gradio-container .svelte-select {
    background: var(--c-surface) !important;
    border-color: var(--c-border) !important;
    color: var(--c-text) !important;
}

/* ── Dataframe / Tablo ───────────────────────────────────────── */
.gradio-container table {
    background: var(--c-surface) !important;
    border-radius: var(--radius) !important;
    overflow: hidden !important;
    border: 1px solid var(--c-border) !important;
    box-shadow: var(--shadow-sm) !important;
}
.gradio-container th {
    background: var(--c-slate) !important;
    color: #e8d5b0 !important;        /* açık amber tonu — slate üzerinde okunur */
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.6px !important;
    padding: 0.55rem 0.85rem !important;
}
.gradio-container td {
    background: var(--c-surface) !important;
    color: var(--c-text) !important;
    border-top: 1px solid var(--c-border) !important;
    font-size: 0.85rem !important;
    padding: 0.45rem 0.85rem !important;
}
.gradio-container tr:hover td {
    background: var(--c-surface2) !important;
}

/* ── Code / JSON editör ──────────────────────────────────────── */
.gradio-container .code-wrap,
.gradio-container .cm-editor {
    background: #fafaf8 !important;
    border: 1.5px solid var(--c-border) !important;
    border-radius: var(--radius) !important;
}
.gradio-container .cm-content {
    color: #7c3a00 !important;        /* koyu amber — kod rengi */
    font-size: 0.84rem !important;
    font-family: 'Cascadia Code', 'Fira Code', 'Consolas', monospace !important;
}
.gradio-container .cm-gutters {
    background: var(--c-surface2) !important;
    border-right: 1px solid var(--c-border) !important;
    color: var(--c-muted) !important;
}

/* ── Accordion ───────────────────────────────────────────────── */
details summary {
    background: var(--c-surface2) !important;
    color: var(--c-muted) !important;
    border: 1px solid var(--c-border) !important;
    border-radius: var(--radius) !important;
    padding: 0.45rem 0.85rem !important;
    cursor: pointer !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    transition: background 0.15s !important;
}
details summary:hover {
    background: #e8e0d4 !important;
    color: var(--c-text) !important;
}
details[open] summary {
    border-radius: var(--radius) var(--radius) 0 0 !important;
    border-bottom-color: var(--c-amber) !important;
    color: var(--c-slate) !important;
}

/* ── File upload ─────────────────────────────────────────────── */
.gradio-container .upload-container,
.gradio-container .file-preview {
    background: var(--c-surface) !important;
    border: 2px dashed var(--c-border) !important;
    border-radius: var(--radius-lg) !important;
    transition: border-color 0.15s, background 0.15s !important;
    color: var(--c-muted) !important;
}
.gradio-container .upload-container:hover {
    border-color: var(--c-amber) !important;
    background: #fffbf5 !important;
}

/* ── Image bileşeni ──────────────────────────────────────────── */
.gradio-container .image-container img {
    border-radius: var(--radius) !important;
    border: 1px solid var(--c-border) !important;
    box-shadow: var(--shadow-sm) !important;
}

/* ── Durum mesajı textbox — başarı/hata renklendirme ─────────── */
/* Gradio textbox içinde ✅ veya ❌ ile başlayan içerik için
   arka planı hafifçe renklendirmek istersen buraya ekleyebilirsin */

/* ── Scrollbar ───────────────────────────────────────────────── */
* {
    scrollbar-width: thin;
    scrollbar-color: var(--c-border) var(--c-surface2);
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--c-surface2); border-radius: 3px; }
::-webkit-scrollbar-thumb { background: #c9bfb2; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--c-amber); }
"""

with gr.Blocks(title="Otomatik Sınav Değerlendirme Sistemi") as demo:

    gr.Markdown("# 📝 Otomatik Sınav Değerlendirme Sistemi")

    with gr.Tabs():

        # ── SEKME 1: Cevap Anahtarı JSON Çıkarıcı + Kriter ─────
        with gr.Tab("📄 Cevap Anahtarı Çıkar"):
            gr.Markdown("### Cevap anahtarlı PDF'i yükle, JSON ve puanlama kriterleri oluştur.")

            # ── Bölüm A: JSON Çıkarma ──────────────────────────────
            gr.Markdown("#### 1️⃣ Cevap Anahtarı JSON'a Çevir")
            with gr.Row():
                with gr.Column():
                    pdf_input  = gr.File(label="Cevap Anahtarlı PDF", file_types=[".pdf"])
                    konu_input = gr.Textbox(
                        label="Konu Adı (boş bırakılırsa dosya adından alınır)",
                        placeholder="örn: atatürk_inkılapları",
                    )
                    api_input  = gr.Radio(
                        choices=[
                            "groq — llama-3.3-70b  (30 RPM / 1K RPD)",
                            "gemini — gemini-2.5-flash  (15 RPM / 1K RPD)",
                            "ollama — qwen2.5:latest  (lokal, limit yok)",
                        ],
                        value="groq — llama-3.3-70b  (30 RPM / 1K RPD)",
                        label="JSON Çıkarma API",
                    )
                    isle_btn   = gr.Button("JSON Çıkar", variant="primary")

                with gr.Column():
                    durum_output = gr.Textbox(label="Durum", lines=5, interactive=False)

            gr.Markdown("---")

            # ── Bölüm B: Kriter Oluşturma ─────────────────────────
            gr.Markdown("#### 2️⃣ Puanlama Kriterleri Oluştur")
            gr.Markdown(
                "_Yeni oluşturduğunuz JSON otomatik seçilir. "
                "Mevcut bir JSON için aşağıdan seçin._"
            )

            with gr.Row():
                with gr.Column(scale=3):
                    kriter_json_secim = gr.Dropdown(
                        choices=json_listesi(),
                        label="Cevap Anahtarı JSON Seç",
                        interactive=True,
                        allow_custom_value=True,
                    )
                    json_yenile_btn = gr.Button("🔄 Listeyi Yenile", variant="secondary", size="sm")

                with gr.Column(scale=1):
                    kriter_api_input = gr.Radio(
                        choices=[
                            "groq — llama-3.3-70b  (30 RPM / 1K RPD)",
                            "gemini — gemini-2.5-flash  (15 RPM / 1K RPD)",
                            "ollama — qwen2.5:latest  (lokal, limit yok)",
                        ],
                        value="groq — llama-3.3-70b  (30 RPM / 1K RPD)",
                        label="Kriter API",
                    )

            kriter_olustur_btn = gr.Button("✨ Kriter Oluştur", variant="primary")
            kriter_durum       = gr.Textbox(label="Durum", lines=4, interactive=False)

            gr.Markdown("##### Üretilen Kriterler (düzenleyebilirsiniz)")
            kriter_editor = gr.Code(
                label="kriterler.json içeriği",
                language="json",
                lines=20,
                interactive=True,
            )

            kriter_onayla_btn = gr.Button(
                "💾 Onayla ve Kaydet", variant="primary", interactive=False
            )
            kriter_kaydet_durum = gr.Textbox(label="Kaydetme Durumu", lines=2, interactive=False)

            # ── Callback'ler ───────────────────────────────────────

            # JSON çıkarıldıktan sonra dropdown'u otomatik güncelle
            def isle_ve_guncelle(pdf, konu, api):
                durum = cevap_anahtari_isle(pdf, konu, api)   # str döner
                return durum, gr.update(choices=json_listesi())

            isle_btn.click(
                fn=isle_ve_guncelle,
                inputs=[pdf_input, konu_input, api_input],
                outputs=[durum_output, kriter_json_secim],
            )

            json_yenile_btn.click(
                fn=json_listesini_guncelle,
                outputs=[kriter_json_secim],
            )

            kriter_olustur_btn.click(
                fn=kriter_olustur_isle,
                inputs=[kriter_json_secim, kriter_api_input],
                outputs=[kriter_durum, kriter_editor, kriter_onayla_btn],
            )

            kriter_onayla_btn.click(
                fn=kriter_onayla_kaydet,
                inputs=[kriter_editor],
                outputs=[kriter_kaydet_durum],
            )

        # ── SEKME 2: OCR ─────────────────────────────────────────
        with gr.Tab("📷 1. OCR Çalıştır"):
            gr.Markdown("### Öğrenci kağıdını yükle, OCR + LLM onarımı çalıştır.")

            with gr.Row():
                with gr.Column(scale=1):
                    p2_pdf_input = gr.File(
                        label="Öğrenci Kağıdı PDF",
                        file_types=[".pdf"],
                    )
                    p2_json_secim = gr.Dropdown(
                        choices=json_listesi(),
                        label="Cevap Anahtarı JSON",
                        interactive=True,
                        allow_custom_value=True,
                    )
                    p2_json_yenile = gr.Button("🔄 Listeyi Yenile", variant="secondary", size="sm")
                    p2_soru_sayisi = gr.Number(
                        label="Soru Sayısı", value=2, precision=0, minimum=1, maximum=10,
                    )
                    p2_ocr_btn = gr.Button("🔍 OCR Çalıştır", variant="primary", size="lg")

                with gr.Column(scale=1):
                    p2_durum = gr.Textbox(label="Durum", lines=6, interactive=False)

            # Callback
            p2_json_yenile.click(fn=json_listesini_guncelle, outputs=[p2_json_secim])

            # OCR butonu → Sekme 3'e geçmeye hazır hale getirir
            # outputs: durum, gorsel, ogrenci_ad, 10x cevap, gozden_btn
            p2_ocr_btn.click(
                fn=ocr_calistir,
                inputs=[p2_pdf_input, p2_json_secim, p2_soru_sayisi],
                outputs=None,  # aşağıda tanımlanacak
            )

        # ── SEKME 3: Gözden Geçir + Puanla ──────────────────────
        with gr.Tab("✏️ 2. Gözden Geçir + Puanla"):
            gr.Markdown("### OCR çıktısını gözden geçir, düzelt, puanla.")
            gr.Markdown("_⚠️ işaretli kelimeler LLM'in düşük güvenle düzelttikleri — kontrol edin._")

            with gr.Row():
                # Sol: PDF görseli
                with gr.Column(scale=1):
                    gr.Markdown("##### Sınav Kağıdı")
                    p3_pdf_gorsel = gr.Image(
                        label="Sayfa Görseli",
                        interactive=False,
                        height=600,
                    )
                    with gr.Row():
                        p3_sayfa_no = gr.Number(
                            label="Sayfa No", value=1, precision=0, minimum=1, maximum=20, scale=1
                        )
                        p3_sayfa_btn = gr.Button("Göster", scale=1)

                # Sağ: Cevaplar + öğrenci adı
                with gr.Column(scale=1):
                    gr.Markdown("##### Öğrenci Adı")
                    p3_ogrenci_ad = gr.Textbox(
                        label="Öğrenci Adı",
                        placeholder="örn: Ali Veli",
                    )

                    gr.Markdown("##### Cevaplar (düzenleyebilirsiniz)")
                    gr.Markdown("_Her soru için OCR+LLM çıktısı — yanlış kelimeleri düzeltin, [?] olanları doldurun._")

                    p3_cevaplar = []
                    for i in range(1, 11):
                        tb = gr.Textbox(
                            label=f"Soru {i} Cevabı",
                            lines=5,
                            max_lines=12,
                            interactive=True,
                            visible=(i <= 2),
                        )
                        p3_cevaplar.append(tb)

            gr.Markdown("---")
            p3_guven_md = gr.HTML(value="", label="")
            p3_puanla_btn = gr.Button(
                "⚖️ Puanla", variant="primary", size="lg", interactive=False
            )
            p3_durum = gr.Textbox(label="Puanlama Durumu", lines=4, interactive=False)

            gr.Markdown("##### Puanlama Sonucu")
            p3_tablo = gr.Dataframe(
                headers=["Soru / Kriter", "Puan", "Açıklama", "Eksikler"],
                interactive=True,
                wrap=True,
            )

            with gr.Accordion("Ham JSON", open=False):
                p3_sonuc_json = gr.Code(
                    label="sonuc.json", language="json", lines=15, interactive=False
                )

            p3_kaydet_btn = gr.Button(
                "💾 Sonucu Kaydet", variant="secondary", interactive=False
            )
            p3_kaydet_durum = gr.Textbox(label="Kaydetme Durumu", lines=1, interactive=False)

            # ── Callback'ler ─────────────────────────────────────

            # Sayfa göster
            p3_sayfa_btn.click(
                fn=pdf_sayfa_goster,
                inputs=[p3_sayfa_no],
                outputs=[p3_pdf_gorsel],
            )

            # Puanla
            p3_puanla_btn.click(
                fn=puanlama_calistir,
                inputs=[p2_json_secim, p3_ogrenci_ad] + p3_cevaplar,
                outputs=[p3_durum, p3_guven_md, p3_tablo, p3_sonuc_json, p3_kaydet_btn],
            )

            # Kaydet
            p3_kaydet_btn.click(
                fn=puanlama_kaydet,
                inputs=[p3_sonuc_json, p3_tablo],
                outputs=[p3_kaydet_durum],
            )

        # OCR butonunun çıktılarını şimdi bağla (p3_ widget'ları tanımlandıktan sonra)
        # Gradio'da .click() sonradan outputs güncellenemiyor — dummy wrap kullan
        def _ocr_ve_aktar(pdf, json_yolu, soru_sayisi):
            return ocr_calistir(pdf, json_yolu, soru_sayisi)

        p2_ocr_btn.click(
            fn=_ocr_ve_aktar,
            inputs=[p2_pdf_input, p2_json_secim, p2_soru_sayisi],
            outputs=[p2_durum, p3_pdf_gorsel, p3_ogrenci_ad]
                    + p3_cevaplar
                    + [p3_puanla_btn],
        )

        # ── SEKME 4: Öğrenci Listesi Yönetimi ───────────────────
        with gr.Tab("👥 Öğrenci Listesi"):
            gr.Markdown("### Sınıf listesini görüntüle, öğrenci ekle veya sil.")

            # ── Bilgi satırı ─────────────────────────────────────
            sinif_bilgi = gr.Markdown(value="_(Listeyi görmek için 'Listeyi Yenile' butonuna basın)_")

            # ── Tablo + Yenile ────────────────────────────────────
            yenile_btn = gr.Button("🔄 Listeyi Yenile", variant="secondary")
            ogrenci_tablo = gr.Dataframe(
                value=None,
                interactive=False,
                label="Öğrenci Listesi",
            )

            # ── Ekle ─────────────────────────────────────────────
            gr.Markdown("#### ➕ Yeni Öğrenci Ekle")
            with gr.Row():
                yeni_ad_input = gr.Textbox(
                    label="Öğrenci Adı",
                    placeholder="örn: Ahmet Yıldız",
                    scale=3,
                )
                ekle_btn = gr.Button("Ekle", variant="primary", scale=1)

            ekle_durum = gr.Textbox(label="İşlem Durumu", interactive=False)

            # ── Sil ──────────────────────────────────────────────
            gr.Markdown("#### 🗑️ Öğrenci Sil")
            gr.Markdown("_Silmek istediğin öğrencinin adını tam yaz veya tablodan ID'yi kopyala._")

            with gr.Row():
                sil_ad_input = gr.Textbox(
                    label="Silinecek Öğrenci Adı (tam ad)",
                    placeholder="örn: Ali Veli",
                    scale=3,
                )
                sil_btn = gr.Button("Sil", variant="stop", scale=1)

            sil_durum = gr.Textbox(label="Silme Durumu", interactive=False)

            # ── Fuzzy Match Test ──────────────────────────────────
            gr.Markdown("#### 🔍 OCR Adı Test Et (Fuzzy Match)")
            with gr.Row():
                ocr_test_input = gr.Textbox(
                    label="OCR'dan gelen ad",
                    placeholder="örn: Ali Vli",
                    scale=3,
                )
                test_btn = gr.Button("Test Et", scale=1)
            fuzzy_sonuc = gr.Textbox(label="Eşleştirme Sonucu", interactive=False)

            # ── Callback'ler ──────────────────────────────────────

            # Yenile butonu
            yenile_btn.click(
                fn=liste_goster,
                inputs=None,
                outputs=[sinif_bilgi, ogrenci_tablo],
            )

            # Ekle butonu → ekle, sonra listeyi güncelle
            ekle_btn.click(
                fn=ogrenci_ekle,
                inputs=[yeni_ad_input],
                outputs=[ekle_durum, ogrenci_tablo],
            ).then(
                fn=liste_goster,
                inputs=None,
                outputs=[sinif_bilgi, ogrenci_tablo],
            )

            # Sil butonu — ada göre sil
            def ogrenci_sil_ada_gore(ad: str):
                ad = ad.strip()
                if not ad:
                    return "⚠️ Silinecek öğrenci adını girin.", _tablo(ogrencileri_yukle().get("ogrenciler", []))
                veri  = ogrencileri_yukle()
                liste = veri.get("ogrenciler", [])
                yeni  = [o for o in liste if o["ad"].lower() != ad.lower()]
                if len(yeni) == len(liste):
                    return f"❌ '{ad}' listede bulunamadı.", _tablo(liste)
                veri["ogrenciler"] = yeni
                ogrencileri_kaydet(veri)
                return f"🗑️ '{ad}' silindi.", _tablo(yeni)

            sil_btn.click(
                fn=ogrenci_sil_ada_gore,
                inputs=[sil_ad_input],
                outputs=[sil_durum, ogrenci_tablo],
            ).then(
                fn=liste_goster,
                inputs=None,
                outputs=[sinif_bilgi, ogrenci_tablo],
            )

            # Fuzzy test butonu
            test_btn.click(
                fn=fuzzy_test,
                inputs=[ocr_test_input],
                outputs=[fuzzy_sonuc],
            )


if __name__ == "__main__":
    demo.launch(share=False, css=CSS)