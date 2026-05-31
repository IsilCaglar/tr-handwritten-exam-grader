"""
pdf_generator.py
================
İki fonksiyon:
    - pdf_bos(konu, sorular, dosya)        → Boş sınav kağıdı
    - pdf_cevap_anahtari(konu, sorular, dosya) → Cevap anahtarlı sınav
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, HRFlowable
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY


# ─────────────────────────────────────────────────────────────
# STİLLER
# ─────────────────────────────────────────────────────────────

def _styles():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    # Türkçe karakter desteği
    try:
        pdfmetrics.registerFont(TTFont("TRFont", "C:/Windows/Fonts/arial.ttf"))
        pdfmetrics.registerFont(TTFont("TRFont-Bold", "C:/Windows/Fonts/arialbd.ttf"))
        FONT = "TRFont"
        FONT_BOLD = "TRFont-Bold"
    except:
        FONT = "Helvetica"
        FONT_BOLD = "Helvetica-Bold"

    base = getSampleStyleSheet()
    return {
        "baslik": ParagraphStyle(
            "baslik", parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=15, spaceAfter=4,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1a1a2e"),
        ),
        "alt_baslik": ParagraphStyle(
            "alt_baslik", parent=base["Normal"],
            fontName=FONT,
            fontSize=10, alignment=TA_CENTER,
            textColor=colors.HexColor("#16213e"),
            spaceAfter=2,
        ),
        "soru_baslik": ParagraphStyle(
            "soru_baslik", parent=base["Normal"],
            fontSize=11, fontName=FONT_BOLD,
            textColor=colors.HexColor("#0f3460"),
            spaceBefore=14, spaceAfter=4,
        ),
        "soru_metin": ParagraphStyle(
            "soru_metin", parent=base["Normal"],
            fontName=FONT,
            fontSize=10, leading=15,
            alignment=TA_JUSTIFY, spaceAfter=6,
        ),
        "cevap_baslik": ParagraphStyle(
            "cevap_baslik", parent=base["Normal"],
            fontSize=9, fontName=FONT_BOLD,
            textColor=colors.HexColor("#2d6a4f"),
            spaceBefore=4, spaceAfter=2,
        ),
        "cevap_metin": ParagraphStyle(
            "cevap_metin", parent=base["Normal"],
            fontName=FONT,
            fontSize=9, leading=13,
            textColor=colors.HexColor("#1b4332"),
            alignment=TA_JUSTIFY,
        ),
        "bilgi": ParagraphStyle(
            "bilgi", parent=base["Normal"],
            fontName=FONT,
            fontSize=9, textColor=colors.HexColor("#555555"),
            alignment=TA_CENTER,
        ),
    }


# ─────────────────────────────────────────────────────────────
# ORTAK BAŞLIK
# ─────────────────────────────────────────────────────────────

def _baslik(konu: str, sorular: list, styles: dict, mod: str) -> list:
    etiket = "— CEVAP ANAHTARI —" if mod == "cevap" else ""
    toplam_puan = sum(s["puan"] for s in sorular)

    story = []
    story.append(Paragraph("T.C. ÖRNEK ÜNİVERSİTESİ", styles["alt_baslik"]))
    story.append(Paragraph("TARİH DERSİ SINAVI", styles["baslik"]))
    story.append(Paragraph(f"Konu: {konu}", styles["alt_baslik"]))
    if etiket:
        story.append(Paragraph(etiket, styles["alt_baslik"]))

    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=colors.HexColor("#0f3460")))
    story.append(Spacer(1, 6))

    if mod == "bos":
        tablo_veri = [
            ["Ad Soyad:", "_" * 35, "Numara:", "_" * 18],
            ["Tarih:",    "_" * 35, "Süre:",   "40 dakika"],
        ]
        tablo = Table(tablo_veri, colWidths=[3*cm, 8*cm, 2.5*cm, 5*cm])
        tablo.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(tablo)

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Toplam Puan: {toplam_puan} | Soru Sayısı: {len(sorular)}",
        styles["bilgi"],
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 10))
    return story


# ─────────────────────────────────────────────────────────────
# BOŞ SINAV
# ─────────────────────────────────────────────────────────────

def pdf_bos(konu: str, sorular: list, dosya: str):
    """
    Boş sınav kağıdı — sadece sorular, cevap kutuları boş.
    Öğrenci elle dolduracak.
    """
    doc = SimpleDocTemplate(
        dosya, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )
    styles = _styles()
    story = _baslik(konu, sorular, styles, "bos")

    for s in sorular:
        story.append(Paragraph(
            f"Soru {s['no']}  ({s['puan']} puan)",
            styles["soru_baslik"],
        ))
        story.append(Paragraph(s["soru"], styles["soru_metin"]))

        # Boş cevap satırları
        for _ in range(8):
            story.append(HRFlowable(
                width="100%", thickness=0.5,
                color=colors.HexColor("#aaaaaa"),
                spaceAfter=11,
            ))
        story.append(Spacer(1, 6))

    doc.build(story)
    print(f"  ✅ Boş sınav → {dosya}")


# ─────────────────────────────────────────────────────────────
# CEVAP ANAHTARLI SINAV
# ─────────────────────────────────────────────────────────────

def pdf_cevap_anahtari(konu: str, sorular: list, dosya: str):
    """
    Cevap anahtarlı sınav — sorular + model cevaplar.
    Öğretmen elinde bulunduracak; Gradio'ya yüklenince
    JSON'a dönüştürülecek.
    """
    doc = SimpleDocTemplate(
        dosya, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )
    styles = _styles()
    story = _baslik(konu, sorular, styles, "cevap")

    for s in sorular:
        story.append(Paragraph(
            f"Soru {s['no']}  ({s['puan']} puan)",
            styles["soru_baslik"],
        ))
        story.append(Paragraph(s["soru"], styles["soru_metin"]))
        story.append(Paragraph("▶ Model Cevap:", styles["cevap_baslik"]))
        story.append(Paragraph(s["cevap"], styles["cevap_metin"]))
        story.append(HRFlowable(
            width="100%", thickness=0.5,
            color=colors.HexColor("#95d5b2"),
            spaceBefore=10, spaceAfter=4,
        ))

    doc.build(story)
    print(f"  ✅ Cevap anahtarı → {dosya}")