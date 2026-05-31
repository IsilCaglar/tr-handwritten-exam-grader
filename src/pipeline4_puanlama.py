"""
pipeline4_puanlama.py
=====================
Pipeline 4 — Otomatik Puanlama

Akış:
    pipeline3_ocr.ocr_pipeline() çıktısı (cevaplar dict)
        + cevap_anahtari.json
        → Groq: her soru için öğrenci cevabını model cevapla karşılaştır
        → puan + gerekçe üret
        → sonuc.json kaydet

Kullanım:
    from pipeline4_puanlama import puanla
    sonuc = puanla(ocr_sonuc, "cevap_anahtari.json")

    veya doğrudan:
    python pipeline4_puanlama.py mesrutiyet.pdf cevap_anahtari.json
"""

import os
import re
import json
import sys
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()


# ─────────────────────────────────────────────────────────────
# ADIM 1 — Tek Soru Puanla
# ─────────────────────────────────────────────────────────────

PUANLAMA_PROMPT = """Sen bir tarih öğretmenisin. Bir öğrencinin sınav cevabını değerlendiriyorsun.

SORU:
{soru}

MODEL CEVAP (referans):
{model_cevap}

ÖĞRENCİNİN CEVABI:
{ogrenci_cevap}

TAM PUAN: {tam_puan}

Değerlendirme kuralları:
- Öğrencinin cevabı model cevaptaki ana fikirleri ne kadar kapsıyor?
- Tarihsel doğruluk önemli; yanlış bilgi puan kırar
- Eksik ama doğru bilgi kısmi puan alır
- Tamamen alakasız veya boş cevap 0 puan
- Puan tam sayı olmalı, 0 ile {tam_puan} arasında
- Cevap metninde [?] işareti veya anlamsız kelimeler varsa o kısmı değerlendirmeye alma

Sadece JSON döndür, başka hiçbir şey yazma:
{{
  "puan": <0-{tam_puan} arası tam sayı>,
  "gerekcesi": "<1-2 cümle Türkçe gerekçe>",
  "eksikler": "<varsa eksik konular, yoksa boş string>"
}}

JSON:"""


# Kriter bazlı puanlama prompt'u
KRITER_PUANLAMA_PROMPT = """Sen bir tarih öğretmenisin. Bir öğrencinin sınav cevabını puanlama kriterlerine göre değerlendiriyorsun.

SORU:
{soru}

ÖĞRENCİNİN CEVABI:
{ogrenci_cevap}

PUANLAMA KRİTERLERİ:
{kriterler_metni}

TAM PUAN: {tam_puan}

Değerlendirme kuralları:
- Her kriter için öğrencinin cevabında o bilginin geçip geçmediğine bak
- Kriter karşılanmışsa tam puanını ver, karşılanmamışsa 0
- Kısmi karşılanmışsa (yakın ama eksik) kriteri yarı puanla değerlendir
- Cevap metninde [?] işareti veya anlamsız kelimeler varsa o kısmı değerlendirmeye alma
- Toplam puan 0 ile {tam_puan} arasında tam sayı olmalı

Sadece JSON döndür, başka hiçbir şey yazma:
{{
  "puan": <0-{tam_puan} arası tam sayı>,
  "kriter_detay": [
    {{"kriter": "<kriter metni>", "tam_puan": <puan>, "alinan": <0, yarisi veya tam>, "aciklama": "<kısa not>"}}
  ],
  "gerekcesi": "<1-2 cümle Türkçe gerekçe>",
  "eksikler": "<karşılanmayan kriterler, yoksa boş string>"
}}

JSON:"""


def _kriterler_metni_uret(kriterler: list) -> str:
    """Kriter listesini prompt için okunabilir formata çevirir."""
    satirlar = []
    for i, k in enumerate(kriterler, 1):
        satirlar.append(f"{i}. {k['kriter']} ({k['puan']} puan)")
    return "\n".join(satirlar)


def soru_puanla(
    soru_no: int,
    soru_metni: str,
    model_cevap: str,
    ogrenci_cevap: str,
    tam_puan: int,
    groq_client,
    kriterler: list = None,   # varsa kriter bazlı puanlama
) -> dict:
    """
    Tek bir soruyu Groq ile puanlar.
    kriterler verilmişse kriter bazlı prompt kullanır, yoksa model_cevap bazlı.
    Dönen dict: {"puan": int, "gerekcesi": str, "eksikler": str, "kriter_detay": list}
    """
    if not ogrenci_cevap or not ogrenci_cevap.strip():
        return {
            "puan": 0,
            "gerekcesi": "Öğrenci bu soruyu boş bırakmış.",
            "eksikler": "Tüm konu eksik.",
            "kriter_detay": [],
        }

    if kriterler:
        mod = "KRİTER"
        prompt = KRITER_PUANLAMA_PROMPT.format(
            soru=soru_metni,
            ogrenci_cevap=ogrenci_cevap,
            kriterler_metni=_kriterler_metni_uret(kriterler),
            tam_puan=tam_puan,
        )
    else:
        mod = "MODEL_CEVAP"
        prompt = PUANLAMA_PROMPT.format(
            soru=soru_metni,
            model_cevap=model_cevap,
            ogrenci_cevap=ogrenci_cevap,
            tam_puan=tam_puan,
        )

    print(f"         [{mod}]", end=" ")

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=768,
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        parsed = json.loads(raw)
        parsed["puan"] = max(0, min(tam_puan, int(parsed.get("puan", 0))))
        parsed.setdefault("gerekcesi", "")
        parsed.setdefault("eksikler", "")
        parsed.setdefault("kriter_detay", [])
        return parsed
    except Exception:
        return {
            "puan": 0,
            "gerekcesi": f"Değerlendirme ayrıştırılamadı: {raw[:200]}",
            "eksikler": "",
            "kriter_detay": [],
        }


# ─────────────────────────────────────────────────────────────
# ADIM 2 — Ana Puanlama Fonksiyonu
# ─────────────────────────────────────────────────────────────

def puanla(ocr_sonuc: dict, cevap_anahtari_yolu: str) -> dict:
    """
    ocr_sonuc   : pipeline3_ocr.ocr_pipeline() çıktısı
    cevap_anahtari_yolu : cevap_anahtari.json dosya yolu

    Otomatik olarak json_kriter/<konu>/kriterler.json arar.
    Bulursa kriter bazlı puanlama, bulamazsa model_cevap bazlı (fallback).

    Dönen dict:
    {
        "ogrenci_adi"   : str,
        "konu"          : str,
        "tarih"         : str,
        "puanlama_modu" : "kriter" | "model_cevap",
        "toplam_puan"   : int,
        "toplam_tam"    : int,
        "sorular"       : [...],
        "hata"          : str
    }
    """
    sonuc = {
        "ogrenci_adi"   : ocr_sonuc.get("ocr_ad", ""),
        "konu"          : "",
        "tarih"         : datetime.now().strftime("%Y-%m-%d %H:%M"),
        "puanlama_modu" : "model_cevap",
        "toplam_puan"   : 0,
        "toplam_tam"    : 0,
        "sorular"       : [],
        "hata"          : "",
    }

    try:
        with open(cevap_anahtari_yolu, encoding="utf-8") as f:
            anahtar = json.load(f)

        sonuc["konu"] = anahtar.get("konu", "")

        # Kriter dosyasını ara
        klasor_adi  = Path(cevap_anahtari_yolu).parent.name
        kriter_yolu = Path("json_kriter") / klasor_adi / "kriterler.json"
        kriter_data = None

        if kriter_yolu.exists():
            with open(kriter_yolu, encoding="utf-8") as f:
                kriter_data = json.load(f)
            sonuc["puanlama_modu"] = "kriter"
            print(f"   ✅ Kriter dosyası bulundu: {kriter_yolu}")
        else:
            print(f"   ⚠️  Kriter yok ({kriter_yolu}) — model_cevap bazlı fallback.")

        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY bulunamadı.")
        client = Groq(api_key=api_key)

        ogrenci_cevaplar = ocr_sonuc.get("cevaplar", {})

        kriter_map = {}
        if kriter_data:
            for ks in kriter_data.get("sorular", []):
                kriter_map[ks["no"]] = ks.get("kriterler", [])

        for soru in anahtar["sorular"]:
            no        = soru["no"]
            tam_puan  = soru["puan"]
            ogrenci_c = ogrenci_cevaplar.get(str(no), "")
            kriterler = kriter_map.get(no)

            print(f"   📝 Soru {no} puanlanıyor... (tam puan: {tam_puan})", end="")

            degerlendirme = soru_puanla(
                soru_no       = no,
                soru_metni    = soru["soru"],
                model_cevap   = soru["model_cevap"],
                ogrenci_cevap = ogrenci_c,
                tam_puan      = tam_puan,
                groq_client   = client,
                kriterler     = kriterler,
            )

            alinan = degerlendirme["puan"]
            sonuc["toplam_puan"] += alinan
            sonuc["toplam_tam"]  += tam_puan

            sonuc["sorular"].append({
                "no"           : no,
                "soru"         : soru["soru"],
                "ogrenci_cevap": ogrenci_c,
                "alinan_puan"  : alinan,
                "tam_puan"     : tam_puan,
                "gerekcesi"    : degerlendirme["gerekcesi"],
                "eksikler"     : degerlendirme["eksikler"],
                "kriter_detay" : degerlendirme.get("kriter_detay", []),
            })

            print(f"      → {alinan}/{tam_puan} — {degerlendirme['gerekcesi'][:80]}")

    except Exception as e:
        sonuc["hata"] = str(e)
        print(f"❌ Pipeline 4 hatası: {e}")

    return sonuc


# ─────────────────────────────────────────────────────────────
# ADIM 3 — JSON Kaydet
# ─────────────────────────────────────────────────────────────

def sonuc_kaydet(puanlama_sonucu: dict, cikti_dizini: str = ".") -> str:
    """
    Puanlama sonucunu JSON olarak kaydeder.
    Dosya adı: sonuc_<ogrenci_adi>_<tarih>.json
    """
    ad    = puanlama_sonucu.get("ogrenci_adi", "bilinmiyor").replace(" ", "_")
    simdi = datetime.now()
    zaman = simdi.strftime("%d%m%Y_%H%M")
    dosya = str(Path(cikti_dizini) / f"sonuc_{ad}_{zaman}.json")
    with open(dosya, "w", encoding="utf-8") as f:
        json.dump(puanlama_sonucu, f, ensure_ascii=False, indent=2)
    print(f"💾 Sonuç kaydedildi: {dosya}")
    return dosya


# ─────────────────────────────────────────────────────────────
# HIZLI TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pdf_yolu       = sys.argv[1] if len(sys.argv) > 1 else "mesrutiyet.pdf"
    anahtar_yolu   = sys.argv[2] if len(sys.argv) > 2 else "cevap_anahtari.json"
    soru_sayisi    = int(sys.argv[3]) if len(sys.argv) > 3 else 2

    print(f"\n=== Pipeline 4 Test: {pdf_yolu} | {anahtar_yolu} ===\n")

    # Pipeline 3 — OCR
    # sys.argv'yi temizle (PaddleOCR argparse çakışması için)
    _argv = sys.argv[:]
    sys.argv = sys.argv[:1]

    from v3_pipeline3_ocr import ocr_pipeline
    ocr_sonuc = ocr_pipeline(
        pdf_yolu,
        soru_sayisi=soru_sayisi,
        cevap_anahtari_yolu=anahtar_yolu,  # sözlük için
    )

    sys.argv = _argv

    if ocr_sonuc.get("hata"):
        print(f"❌ OCR hatası: {ocr_sonuc['hata']}")
        sys.exit(1)

    print("\n" + "─" * 50)
    print("⚖️  Puanlama başlıyor...")
    print("─" * 50)

    # Pipeline 4 — Puanlama
    puanlama = puanla(ocr_sonuc, anahtar_yolu)

    # Sonuçları ekrana yaz
    print("\n" + "═" * 50)
    print(f"👤 Öğrenci  : {puanlama['ogrenci_adi']}")
    print(f"📚 Konu     : {puanlama['konu']}")
    print(f"⚙️  Mod      : {puanlama['puanlama_modu'].upper()}")
    print(f"🏆 Toplam   : {puanlama['toplam_puan']} / {puanlama['toplam_tam']}")
    print("─" * 50)
    for s in puanlama["sorular"]:
        print(f"\nSoru {s['no']}  →  {s['alinan_puan']}/{s['tam_puan']} puan")
        print(f"  Gerekçe : {s['gerekcesi']}")
        if s["eksikler"]:
            print(f"  Eksikler: {s['eksikler']}")
        if s.get("kriter_detay"):
            print("  Kriter detay:")
            for k in s["kriter_detay"]:
                isaret = "✅" if k.get("alinan", 0) >= k.get("tam_puan", 1) else ("🟡" if k.get("alinan", 0) > 0 else "❌")
                print(f"    {isaret} {k.get('kriter','')[:60]}  →  {k.get('alinan',0)}/{k.get('tam_puan',0)}")
    print("═" * 50)

    # Kaydet
    sonuc_kaydet(puanlama)