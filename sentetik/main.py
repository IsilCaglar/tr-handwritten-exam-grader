"""
main.py
=======
Kullanım:
    python main.py --api gemini
    python main.py --api groq
    python main.py --api ollama

konular.txt formatı:
    1. Konu Adı
    Referans paragraf (birden fazla satır olabilir)
    (boş satır)
    2. Diğer Konu
    ...

Klasör yapısı:
    output/
        konu_adi/
            bos_sinav.pdf
            cevap_anahtari.pdf
"""

import os
import re
import argparse
from pathlib import Path

from ai_generator import generate_with_gemini, generate_with_groq, generate_with_ollama
from pdf_generator import pdf_bos, pdf_cevap_anahtari


# ─────────────────────────────────────────────────────────────
# YARDIMCI
# ─────────────────────────────────────────────────────────────

def konulari_oku(dosya: str = "konular.txt") -> list[dict]:
    """
    konular.txt formatı:
        1. Konu Adı
        Referans paragraf satır 1
        Referans paragraf satır 2

        2. Diğer Konu
        ...

    Döndürür:
        [{"konu": "...", "referans": "..."}, ...]
    """
    sonuc = []
    mevcut_konu = None
    mevcut_referans_satirlar = []

    def kaydet():
        if mevcut_konu:
            sonuc.append({
                "konu": mevcut_konu,
                "referans": " ".join(mevcut_referans_satirlar).strip(),
            })

    with open(dosya, encoding="utf-8") as f:
        for satir in f:
            satir = satir.rstrip()

            # Numara ile başlayan satır → yeni konu
            eslesen = re.match(r"^\d+\.\s+(.+)$", satir)
            if eslesen:
                kaydet()
                mevcut_konu = eslesen.group(1).strip()
                mevcut_referans_satirlar = []
            elif satir.strip() == "":
                # Boş satır → referans devam edebilir, atla
                continue
            else:
                # Referans metni satırı
                if mevcut_konu:
                    mevcut_referans_satirlar.append(satir.strip())

    kaydet()  # Son konuyu kaydet
    return sonuc


def klasor_adi(konu: str) -> str:
    """Konu adını klasör adına uygun hale getirir."""
    return re.sub(r"[^\w\s-]", "", konu).strip().replace(" ", "_").lower()


# ─────────────────────────────────────────────────────────────
# ANA FONKSİYON
# ─────────────────────────────────────────────────────────────

def pipeline(api: str, model: str = "qwen2.5:latest", soru_sayisi: int = 2):
    konular = konulari_oku("konular.txt")

    if not konular:
        print("❌ konular.txt boş veya okunamadı.")
        return

    print(f"\n📚 {len(konular)} konu bulundu.")
    print(f"🤖 Kullanılan API: {api.upper()}\n")

    output_root = Path("output")

    for item in konular:
        konu = item["konu"]
        referans = item["referans"]

        print(f"─── {konu} ───")
        if referans:
            print(f"  📖 Referans metin: {referans[:60]}...")
        else:
            print(f"  ⚠️  Referans metin yok, modelin kendi bilgisinden üretecek.")

        # Klasörü oluştur
        klasor = output_root / klasor_adi(konu)
        klasor.mkdir(parents=True, exist_ok=True)

        # Soru üret
        print(f"  ⏳ Sorular üretiliyor...")
        try:
            if api == "gemini":
                sorular = generate_with_gemini(konu, soru_sayisi, referans)
            elif api == "groq":
                sorular = generate_with_groq(konu, soru_sayisi, referans)
            elif api == "ollama":
                sorular = generate_with_ollama(konu, soru_sayisi, referans, model=model)
            else:
                raise ValueError(f"Geçersiz API seçimi: {api}")
        except Exception as e:
            print(f"  ❌ Soru üretilemedi: {e}")
            continue

        print(f"  ✅ {len(sorular)} soru üretildi")

        # PDF üret
        pdf_bos(konu, sorular, str(klasor / "bos_sinav.pdf"))
        pdf_cevap_anahtari(konu, sorular, str(klasor / "cevap_anahtari.pdf"))

    print(f"\n🎉 Tamamlandı! Çıktılar: {output_root.resolve()}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sınav kağıdı üretici")
    parser.add_argument(
        "--api",
        choices=["gemini", "groq", "ollama"],
        required=True,
        help="Kullanılacak AI API",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:latest",
        help="Ollama için model adı (varsayılan: qwen2.5:latest)",
    )
    parser.add_argument(
        "--soru",
        type=int,
        default=2,
        help="Konu başına soru sayısı (varsayılan: 2)",
    )
    args = parser.parse_args()
    pipeline(api=args.api, model=args.model, soru_sayisi=args.soru)