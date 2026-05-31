"""
pipeline2_kriter.py
===================
Pipeline 2 Ek — Kriter Çıkarıcı

Görev:
    Mevcut cevap_anahtari.json dosyasındaki model_cevap metinlerinden
    puanlama kriterleri üretir ve json_kriter/<konu_klasoru>/kriterler.json
    olarak kaydeder.

Klasör bağlantısı:
    json_cvp/2meşrutiyet/cevap_anahtari.json
    json_kriter/2meşrutiyet/kriterler.json   ← aynı klasör adı

Çıktı formatı:
    {
      "konu": "II. Meşrutiyet Dönemi",
      "kaynak_json": "json_cvp/2meşrutiyet/cevap_anahtari.json",
      "sorular": [
        {
          "no": 1,
          "tam_puan": 50,
          "kriterler": [
            {"kriter": "İttihat ve Terakki Cemiyeti'nden bahsetmiş", "puan": 15},
            {"kriter": "Abdülhamid'in baskıcı yönetimine değinmiş",  "puan": 10},
            {"kriter": "Kanun-i Esasi / anayasal monarşiden bahsetmiş", "puan": 15},
            {"kriter": "23 Temmuz 1908'i veya Temmuz'u belirtmiş",  "puan": 10}
          ]
        }
      ]
    }

Desteklenen API'ler:
    - gemini  : gemini-2.0-flash (varsayılan)
    - groq    : llama-3.3-70b-versatile
    - ollama  : qwen2.5:latest (localhost:11434)

Kullanım:
    # Tek JSON için
    from pipeline2_kriter import kriter_uret
    sonuc = kriter_uret("json_cvp/2meşrutiyet/cevap_anahtari.json", api="groq")

    # Toplu (mevcut tüm json_cvp'ler)
    python pipeline2_kriter.py

    # Tek dosya, model seç
    python pipeline2_kriter.py json_cvp/2meşrutiyet/cevap_anahtari.json groq
    python pipeline2_kriter.py json_cvp/2meşrutiyet/cevap_anahtari.json ollama
"""

import os
import re
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────────────────────
# SABITLER
# ─────────────────────────────────────────────────────────────

JSON_CVP_ROOT    = Path("json_cvp")
JSON_KRITER_ROOT = Path("json_kriter")

JSON_KRITER_ROOT.mkdir(exist_ok=True)

# Groq ve Ollama için model seçimleri
GROQ_MODEL   = "llama-3.3-70b-versatile"
OLLAMA_MODEL = "qwen2.5:latest"
OLLAMA_URL   = "http://localhost:11434"

KRITER_PROMPT = """Sen deneyimli bir tarih öğretmenisin. Aşağıdaki sınav sorusu ve model cevabı için puanlama kriterleri oluştur.

SORU:
{soru}

MODEL CEVAP:
{model_cevap}

TAM PUAN: {tam_puan}

Görevin:
- Model cevaptaki ana fikirleri ayrı kriterler olarak belirle
- Her kritere puan ata (toplamı tam puana eşit olmalı)
- Kriterler kısa ve net olmalı (öğrencinin o bilgiyi yazdığını kontrol etmek için)
- 3-5 kriter arası ideal, çok parçalama
- Kısmi puan verilebilecek kriterler ayrı tutulabilir

Sadece JSON döndür, başka hiçbir şey yazma:
{{
  "kriterler": [
    {{"kriter": "<öğrencinin yazmış olması gereken bilgi>", "puan": <puan>}},
    {{"kriter": "<öğrencinin yazmış olması gereken bilgi>", "puan": <puan>}}
  ]
}}

Önemli: Tüm kriterlerin puanları toplamı tam olarak {tam_puan} olmalı.

JSON:"""


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Puan toplamı düzeltme
# ─────────────────────────────────────────────────────────────

def _puan_toplamini_duzenle(kriterler: list, tam_puan: int) -> list:
    """
    Kriter puanlarının toplamını tam puana eşitler.
    Fark varsa en büyük puanlı kritere eklenir/çıkarılır
    (son kritere körce eklemek negatife itebilir).
    """
    if not kriterler:
        return kriterler

    toplam = sum(k.get("puan", 0) for k in kriterler)
    fark = tam_puan - toplam

    if fark != 0:
        # En büyük puanlı kriteri bul — ona eklemek en güvenli
        max_idx = max(range(len(kriterler)), key=lambda i: kriterler[i].get("puan", 0))
        kriterler[max_idx]["puan"] = max(0, kriterler[max_idx].get("puan", 0) + fark)

    return kriterler


def _parse_kriter_json(raw: str, tam_puan: int) -> list:
    """Ham LLM yanıtından kriter listesini çıkarır ve puan toplamını düzeltir."""
    cleaned = re.sub(r"```json|```", "", raw).strip()
    parsed  = json.loads(cleaned)
    kriterler = parsed.get("kriterler", [])
    return _puan_toplamini_duzenle(kriterler, tam_puan)


# ─────────────────────────────────────────────────────────────
# LLM — Gemini
# ─────────────────────────────────────────────────────────────

def llm_kriter_uret_gemini(soru: str, model_cevap: str, tam_puan: int) -> list:
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY bulunamadı.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    prompt = KRITER_PROMPT.format(soru=soru, model_cevap=model_cevap, tam_puan=tam_puan)
    raw    = model.generate_content(prompt).text

    return _parse_kriter_json(raw, tam_puan)


# ─────────────────────────────────────────────────────────────
# LLM — Groq
# ─────────────────────────────────────────────────────────────

def llm_kriter_uret_groq(soru: str, model_cevap: str, tam_puan: int) -> list:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY bulunamadı.")

    client = Groq(api_key=api_key)
    prompt = KRITER_PROMPT.format(soru=soru, model_cevap=model_cevap, tam_puan=tam_puan)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,   # kriter üretimi için hafif yaratıcılık iyi
        max_tokens=1024,
    )
    raw = response.choices[0].message.content.strip()

    return _parse_kriter_json(raw, tam_puan)


# ─────────────────────────────────────────────────────────────
# LLM — Ollama
# ─────────────────────────────────────────────────────────────

def llm_kriter_uret_ollama(soru: str, model_cevap: str, tam_puan: int,
                            model: str = OLLAMA_MODEL) -> list:
    import requests

    prompt = KRITER_PROMPT.format(soru=soru, model_cevap=model_cevap, tam_puan=tam_puan)

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model"      : model,
            "prompt"     : prompt,
            "stream"     : False,
            "keep_alive" : "10m",
            "options"    : {"num_predict": 1024, "temperature": 0.2},
        },
        timeout=300,
    )
    response.raise_for_status()
    raw = response.json()["response"]

    return _parse_kriter_json(raw, tam_puan)


# ─────────────────────────────────────────────────────────────
# DISPATCHER — API seçimine göre yönlendir
# ─────────────────────────────────────────────────────────────

def _llm_cagir(soru: str, model_cevap: str, tam_puan: int, api: str) -> list:
    api = api.lower().strip()
    if api == "gemini":
        return llm_kriter_uret_gemini(soru, model_cevap, tam_puan)
    elif api == "groq":
        return llm_kriter_uret_groq(soru, model_cevap, tam_puan)
    elif api == "ollama":
        return llm_kriter_uret_ollama(soru, model_cevap, tam_puan)
    else:
        raise ValueError(f"Desteklenmeyen API: '{api}'. Seçenekler: gemini, groq, ollama")


# ─────────────────────────────────────────────────────────────
# ANA FONKSİYON — Tek JSON için kriter üret ve kaydet
# ─────────────────────────────────────────────────────────────

def kriter_uret(cevap_anahtari_yolu: str, api: str = "gemini") -> dict:
    """
    Tek bir cevap_anahtari.json için kriter üretir ve json_kriter'e kaydeder.

    Parametreler:
        cevap_anahtari_yolu : json_cvp/.../cevap_anahtari.json yolu
        api                 : "gemini" | "groq" | "ollama"

    Döner:
        {
            "kriter_yolu": str,
            "konu"       : str,
            "sorular"    : [...],
            "hata"       : str
        }
    """
    sonuc = {"kriter_yolu": "", "konu": "", "sorular": [], "hata": ""}

    try:
        cevap_yolu = Path(cevap_anahtari_yolu)
        if not cevap_yolu.exists():
            raise FileNotFoundError(f"Dosya bulunamadı: {cevap_anahtari_yolu}")

        with open(cevap_yolu, encoding="utf-8") as f:
            anahtar = json.load(f)

        konu    = anahtar.get("konu", "")
        sorular = anahtar.get("sorular", [])

        klasor_adi    = cevap_yolu.parent.name
        kriter_klasor = JSON_KRITER_ROOT / klasor_adi
        kriter_klasor.mkdir(parents=True, exist_ok=True)
        kriter_yolu = kriter_klasor / "kriterler.json"

        print(f"   🤖 API: {api.upper()}")

        kriter_sorular = []
        for soru in sorular:
            no         = soru["no"]
            tam_puan   = soru["puan"]
            soru_metni = soru["soru"]
            model_cvp  = soru["model_cevap"]

            print(f"   🔍 Soru {no} için kriter üretiliyor... (tam puan: {tam_puan})")

            kriterler = _llm_cagir(soru_metni, model_cvp, tam_puan, api)

            print(f"      → {len(kriterler)} kriter üretildi:")
            for k in kriterler:
                print(f"         • {k['kriter']} ({k['puan']} puan)")

            # Puan toplamı kontrolü (bilgi amaçlı)
            toplam = sum(k.get("puan", 0) for k in kriterler)
            if toplam != tam_puan:
                print(f"      ⚠️  Puan toplamı {toplam} ≠ {tam_puan} — düzeltildi")

            kriter_sorular.append({
                "no"       : no,
                "soru"     : soru_metni,
                "tam_puan" : tam_puan,
                "kriterler": kriterler,
            })

        kriter_veri = {
            "konu"        : konu,
            "kaynak_json" : str(cevap_yolu),
            "api"         : api,          # hangi modelle üretildiği bilgisi
            "sorular"     : kriter_sorular,
        }

        with open(kriter_yolu, "w", encoding="utf-8") as f:
            json.dump(kriter_veri, f, ensure_ascii=False, indent=2)

        print(f"   💾 Kriterler kaydedildi: {kriter_yolu}")

        sonuc["kriter_yolu"] = str(kriter_yolu)
        sonuc["konu"]        = konu
        sonuc["sorular"]     = kriter_sorular

    except json.JSONDecodeError as e:
        sonuc["hata"] = f"JSON parse hatası — LLM geçerli JSON üretemedi: {e}"
        print(f"❌ {sonuc['hata']}")
    except Exception as e:
        sonuc["hata"] = str(e)
        print(f"❌ Kriter üretim hatası: {e}")

    return sonuc


# ─────────────────────────────────────────────────────────────
# TOPLU GÜNCELLEME — Mevcut tüm json_cvp'leri işle
# ─────────────────────────────────────────────────────────────

def toplu_kriter_uret(api: str = "gemini", uzerine_yaz: bool = False) -> dict:
    """
    json_cvp altındaki tüm cevap_anahtari.json dosyaları için kriter üretir.

    Parametreler:
        api         : "gemini" | "groq" | "ollama"
        uzerine_yaz : True → mevcut kriterler.json üzerine yazar
                      False → zaten var olanları atlar (varsayılan)

    Döner: {"islenen": [...], "atlanan": [...], "hatali": [...]}
    """
    ozet = {"islenen": [], "atlanan": [], "hatali": []}

    tum_jsonlar = list(JSON_CVP_ROOT.rglob("cevap_anahtari.json"))
    print(f"\n=== Toplu Kriter Üretimi ({api.upper()}): {len(tum_jsonlar)} JSON bulundu ===\n")

    for json_yolu in tum_jsonlar:
        klasor_adi  = json_yolu.parent.name
        kriter_yolu = JSON_KRITER_ROOT / klasor_adi / "kriterler.json"

        if kriter_yolu.exists() and not uzerine_yaz:
            print(f"⏭️  Atlandı (zaten var): {klasor_adi}")
            ozet["atlanan"].append(klasor_adi)
            continue

        print(f"\n📂 İşleniyor: {klasor_adi}")
        sonuc = kriter_uret(str(json_yolu), api=api)

        if sonuc["hata"]:
            ozet["hatali"].append({"klasor": klasor_adi, "hata": sonuc["hata"]})
        else:
            ozet["islenen"].append(klasor_adi)

    print(f"\n=== Özet ===")
    print(f"✅ İşlenen  : {len(ozet['islenen'])} → {ozet['islenen']}")
    print(f"⏭️  Atlanan  : {len(ozet['atlanan'])} → {ozet['atlanan']}")
    if ozet["hatali"]:
        print(f"❌ Hatalı   : {len(ozet['hatali'])} → {[h['klasor'] for h in ozet['hatali']]}")

    return ozet


# ─────────────────────────────────────────────────────────────
# YARDIMCI — Kriter dosyasını yükle / kaydet
# ─────────────────────────────────────────────────────────────

def kriter_yukle(cevap_anahtari_yolu: str) -> dict | None:
    """
    cevap_anahtari.json yolundan karşılık gelen kriterler.json'ı yükler.
    Yoksa None döner (pipeline 4 fallback kullanır).
    """
    klasor_adi  = Path(cevap_anahtari_yolu).parent.name
    kriter_yolu = JSON_KRITER_ROOT / klasor_adi / "kriterler.json"

    if not kriter_yolu.exists():
        return None

    with open(kriter_yolu, encoding="utf-8") as f:
        return json.load(f)


def kriter_kaydet(kriter_veri: dict, cevap_anahtari_yolu: str) -> str:
    """
    Gradio'dan gelen düzenlenmiş kriter verisini kaydeder.
    Döner: kaydedilen dosya yolu
    """
    klasor_adi    = Path(cevap_anahtari_yolu).parent.name
    kriter_klasor = JSON_KRITER_ROOT / klasor_adi
    kriter_klasor.mkdir(parents=True, exist_ok=True)
    kriter_yolu   = kriter_klasor / "kriterler.json"

    with open(kriter_yolu, "w", encoding="utf-8") as f:
        json.dump(kriter_veri, f, ensure_ascii=False, indent=2)

    return str(kriter_yolu)


# ─────────────────────────────────────────────────────────────
# HIZLI TEST / TOPLU ÇALIŞTIRMA
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Kullanım:
    #   python pipeline2_kriter.py                              → toplu, gemini
    #   python pipeline2_kriter.py --api groq                   → toplu, groq
    #   python pipeline2_kriter.py json_cvp/.../c.json          → tek, gemini
    #   python pipeline2_kriter.py json_cvp/.../c.json groq     → tek, groq
    #   python pipeline2_kriter.py json_cvp/.../c.json ollama   → tek, ollama
    #   python pipeline2_kriter.py --api ollama --uzerine-yaz   → toplu + üzerine yaz

    args    = sys.argv[1:]
    api     = "gemini"
    uzerine = False
    yol     = None

    # Basit argüman ayrıştırma
    i = 0
    while i < len(args):
        if args[i] == "--api" and i + 1 < len(args):
            api = args[i + 1]
            i += 2
        elif args[i] == "--uzerine-yaz":
            uzerine = True
            i += 1
        elif not args[i].startswith("--"):
            # İlk serbest argüman: yol; ikincisi: api kısayolu
            if yol is None:
                yol = args[i]
            else:
                api = args[i]
            i += 1
        else:
            i += 1

    if yol:
        print(f"\n=== Kriter Üretimi: {yol} | API: {api.upper()} ===\n")
        sonuc = kriter_uret(yol, api=api)
        if not sonuc["hata"]:
            print(f"\n✅ Tamamlandı: {sonuc['kriter_yolu']}")
        else:
            print(f"\n❌ Hata: {sonuc['hata']}")
    else:
        toplu_kriter_uret(api=api, uzerine_yaz=uzerine)

"""
# Tek dosya, model karşılaştırması için:
python pipeline2_kriter.py json_cvp/2meşrutiyet/cevap_anahtari.json gemini
python pipeline2_kriter.py json_cvp/2meşrutiyet/cevap_anahtari.json groq
python pipeline2_kriter.py json_cvp/2meşrutiyet/cevap_anahtari.json ollama

# Toplu, hepsini groq ile üret:
python pipeline2_kriter.py --api groq

# Toplu, mevcut üzerine yaz:
python pipeline2_kriter.py --api gemini --uzerine-yaz
"""