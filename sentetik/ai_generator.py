"""
ai_generator.py
===============
Fonksiyonlar:
    - generate_with_gemini(konu, soru_sayisi, referans_metin)
    - generate_with_groq(konu, soru_sayisi, referans_metin)
    - generate_with_ollama(konu, soru_sayisi, referans_metin, model)

Her biri aynı formatta liste döner:
    [
        {
            "no": 1,
            "soru": "...",
            "cevap": "...",
            "puan": 50
        },
        ...
    ]
"""

import os
import json
import re
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────────────────────
# ORTAK PROMPT
# ─────────────────────────────────────────────────────────────

def _prompt(konu: str, soru_sayisi: int, referans_metin: str = "") -> str:
    referans_bolumu = f"""
Referans Metin:
\"\"\"
{referans_metin}
\"\"\"

ÖNEMLI: Soruları ve model cevapları YALNIZCA yukarıdaki referans metne dayandır.
Metinde olmayan bilgileri kesinlikle ekleme.
""" if referans_metin.strip() else ""

    return f"""Sen bir üniversite tarih dersi öğretim görevlisisin.
"{konu}" konusunda lisans düzeyinde {soru_sayisi} adet klasik (açık uçlu) sınav sorusu üret.
{referans_bolumu}
Kurallar:
- Sorular ve cevaplar YALNIZCA Türkçe olmalı
- Türkçe dışında hiçbir dilde kelime kullanma (İngilizce, İspanyolca, Arapça vb. kesinlikle yasak)
- Her soru kısa cevaplı olmalı (3-5 cümle yeterli)
- Sorular "Açıklayınız", "Tanımlayınız", "Karşılaştırınız" gibi yönergeler içermeli
- Cevaplar model cevap niteliğinde, net ve akademik olmalı
- Her soruya eşit puan ver (toplamda 100 olacak şekilde)

SADECE aşağıdaki JSON formatında yanıt ver, başka hiçbir şey yazma:
{{
    "sorular": [
        {{
            "no": 1,
            "soru": "...",
            "cevap": "...",
            "puan": {100 // soru_sayisi}
        }}
    ]
}}"""


def _parse_response(raw: str) -> list:
    """Ham API çıktısından JSON'u temizleyip ayrıştırır."""
    cleaned = re.sub(r"```json|```", "", raw).strip()
    data = json.loads(cleaned)
    return data["sorular"]


# ─────────────────────────────────────────────────────────────
# GEMINI
# ─────────────────────────────────────────────────────────────

def generate_with_gemini(konu: str, soru_sayisi: int = 2, referans_metin: str = "") -> list:
    """
    Google Gemini API ile soru üretir.
    .env dosyasında GEMINI_API_KEY olmalı.
    """
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY bulunamadı. .env dosyasını kontrol et.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    prompt = _prompt(konu, soru_sayisi, referans_metin)
    response = model.generate_content(prompt)
    return _parse_response(response.text)


# ─────────────────────────────────────────────────────────────
# GROQ
# ─────────────────────────────────────────────────────────────

def generate_with_groq(konu: str, soru_sayisi: int = 2, referans_metin: str = "") -> list:
    """
    Groq API ile soru üretir (llama-3.3-70b-versatile modeli).
    .env dosyasında GROQ_API_KEY olmalı.
    """
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY bulunamadı. .env dosyasını kontrol et.")

    client = Groq(api_key=api_key)
    prompt = _prompt(konu, soru_sayisi, referans_metin)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )
    return _parse_response(response.choices[0].message.content)


# ─────────────────────────────────────────────────────────────
# OLLAMA
# ─────────────────────────────────────────────────────────────

def generate_with_ollama(konu: str, soru_sayisi: int = 2, referans_metin: str = "", model: str = "qwen2.5:latest") -> list:
    """
    Ollama üzerinden local model ile soru üretir.
    Ollama kurulu ve model pull edilmiş olmalı.
    """
    import requests

    prompt = _prompt(konu, soru_sayisi, referans_metin)

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.5,
                "num_predict": 1024,
            },
        },
        timeout=300,
    )
    response.raise_for_status()
    raw = response.json()["response"]
    return _parse_response(raw)