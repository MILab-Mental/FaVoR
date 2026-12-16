"""Build native editable PowerPoint deck (OUTPUT/figs/主图/元素/FaVoR_Schematics_Editable.pptx)
matching user's Fig1/Fig2.pptx visual language (icon-driven, low-text, exact FaVoR palette).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
ELEM_DIR = ROOT / "OUTPUT/figs/主图/元素"
LOCAL_MAT = ROOT / "OUTPUT/figs/参考/本地素材/素材"
OUT_PPTX = ELEM_DIR / "FaVoR_Schematics_Editable.pptx"

FONT = "Arial"


def rgb(hex_s: str) -> RGBColor:
    h = hex_s.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


PAL = {
    "green_bg": rgb("#D9EFE2"), "green_ec": rgb("#6EB288"), "green_dk": rgb("#3A8057"),
    "orange_bg": rgb("#FDE2C4"), "orange_ec": rgb("#E89B4C"), "orange_dk": rgb("#C4711E"),
    "pink_bg": rgb("#FAD9E8"), "pink_ec": rgb("#E076A8"), "pink_dk": rgb("#C0437D"),
    "purple_bg": rgb("#E8DDF6"), "purple_ec": rgb("#9B7EC8"), "purple_dk": rgb("#6C4FA0"),
    "blue_bg": rgb("#E2E6F5"), "blue_ec": rgb("#8690C2"), "blue_dk": rgb("#4C5896"),
    "white": rgb("#FFFFFF"), "bg": rgb("#F8F9FB"), "border": rgb("#D2D6DC"),
    "ink": rgb("#1F2937"), "sub": rgb("#525B68"), "arrow": rgb("#2B3440"),
}


def add_title(slide, text: str):
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.20), Inches(12.4), Inches(0.48))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.name = FONT
    p.font.size = Pt(17)
    p.font.bold = True
    p.font.color.rgb = PAL["ink"]


def add_card(slide, x, y, w, h, fc, ec, title="", sub="", title_size=13, sub_size=9.5,
             title_col=None, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, lw=1.25):
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fc
    sh.line.color.rgb = ec
    sh.line.width = Pt(lw)
    if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sh.adjustments[0] = 0.10
        except Exception:
            pass
    if title or sub:
        tf = sh.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = title
        p.font.name = FONT
        p.font.size = Pt(title_size)
        p.font.bold = True
        p.font.color.rgb = title_col or PAL["ink"]
        if sub:
            p2 = tf.add_paragraph()
            p2.alignment = PP_ALIGN.CENTER
            p2.text = sub
            p2.font.name = FONT
            p2.font.size = Pt(sub_size)
            p2.font.color.rgb = PAL["sub"]
    return sh


def add_token_bar(slide, x, y, w, h, n_seg, fc, ec):
    sh_h = h / n_seg
    for i in range(n_seg):
        r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + i * sh_h), Inches(w), Inches(sh_h))
        r.fill.solid()
        r.fill.fore_color.rgb = fc
        r.line.color.rgb = ec
        r.line.width = Pt(0.75)


def add_arrow(slide, x, y, w, h, fc=None, direction="right"):
    kind = {"right": MSO_SHAPE.RIGHT_ARROW, "down": MSO_SHAPE.DOWN_ARROW, "up": MSO_SHAPE.UP_ARROW}[direction]
    sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fc or PAL["arrow"]
    sh.line.fill.background()
    return sh


def add_pic_fit(slide, path: Path, x, y, w, h):
    if not path.exists():
        return
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    nw, nh = iw * scale, ih * scale
    slide.shapes.add_picture(str(path), Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2),
                             width=Inches(nw), height=Inches(nh))


def add_mse_sigreg(slide, x, y, w, h):
    add_card(slide, x + 0.05, y, w - 0.10, 0.42, PAL["blue_bg"], PAL["blue_ec"], "MSE + SIGReg", title_size=10)
    add_arrow(slide, x + w / 2 - 0.10, y + 0.44, 0.20, 0.22, PAL["arrow"], direction="up")
    add_card(slide, x, y + 0.68, w, h - 0.68, PAL["white"], PAL["border"], lw=1.0)
    add_token_bar(slide, x + 0.18, y + 0.86, 0.24, h - 1.04, 6, PAL["green_bg"], PAL["green_dk"])
    for k in range(3):
        add_token_bar(slide, x + 0.62 + k * 0.20, y + 0.86 + k * 0.10, 0.18, h - 1.32, 5, PAL["purple_bg"], PAL["purple_dk"])


def build_slide1(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(sl, "Fig. 1a · Multimodal Clinical Acquisition → FaVoR → Downstream Tasks")
    # 3-step acquisition strip using user's local assets
    add_card(sl, 0.35, 0.90, 6.25, 5.85, PAL["bg"], PAL["border"], lw=1.0)
    steps = [
        (0.55, LOCAL_MAT / "采集v3.png", "AV Reading"),
        (2.60, LOCAL_MAT / "自评量表v5.png", "Self-Report"),
        (4.65, LOCAL_MAT / "面诊v3.png", "Clinical Dx"),
    ]
    for i, (sx, p, lbl) in enumerate(steps):
        add_card(sl, sx, 1.35, 1.80, 4.75, PAL["white"], PAL["border"], lw=0.8)
        add_pic_fit(sl, p, sx + 0.06, 1.50, 1.68, 3.85)
        add_card(sl, sx + 0.10, 5.55, 1.60, 0.42, PAL["white"], PAL["white"], lbl, title_size=11)
        if i < 2:
            add_arrow(sl, sx + 1.84, 3.55, 0.20, 0.26, PAL["pink_dk"])

    add_arrow(sl, 6.68, 3.65, 0.36, 0.32, PAL["pink_dk"])
    add_card(sl, 7.12, 2.75, 1.65, 2.15, PAL["pink_bg"], PAL["pink_ec"], "FaVoR", title_size=18, lw=1.8)
    add_arrow(sl, 8.85, 3.65, 0.36, 0.32, PAL["pink_dk"])

    add_card(sl, 9.30, 0.90, 3.68, 5.85, PAL["bg"], PAL["border"], lw=1.0)
    add_pic_fit(sl, ELEM_DIR / "elem_clinical_tasks.png", 9.45, 1.75, 3.38, 3.90)
    add_card(sl, 9.60, 5.90, 3.10, 0.45, PAL["bg"], PAL["bg"], "", "Emotion · Intensity · Clinical Risk", sub_size=11)


def build_slide2(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(sl, "Fig. 2a · Multi-Clip Instance-8 MIL")
    add_card(sl, 0.40, 1.20, 12.50, 5.30, PAL["bg"], PAL["border"], lw=1.0)
    add_card(sl, 0.70, 2.35, 2.00, 2.80, PAL["white"], PAL["orange_ec"], "Interview", "Video + Audio", title_size=13)
    add_arrow(sl, 2.82, 3.60, 0.34, 0.30)
    add_card(sl, 3.28, 2.35, 1.85, 2.80, PAL["white"], PAL["blue_ec"], "×8 Clips", "", title_size=13, title_col=PAL["blue_dk"])
    add_arrow(sl, 5.25, 3.60, 0.34, 0.30)
    add_card(sl, 5.70, 2.35, 2.10, 2.80, PAL["pink_bg"], PAL["pink_ec"], "FaVoR-VA", title_size=15)
    add_arrow(sl, 7.92, 3.60, 0.34, 0.30)
    add_card(sl, 8.38, 2.35, 2.05, 2.80, PAL["purple_bg"], PAL["purple_ec"], "Attention MIL", "Σ αₖ hₖ", title_size=13)
    add_arrow(sl, 10.55, 3.60, 0.34, 0.30, PAL["pink_dk"])
    add_card(sl, 11.00, 2.35, 1.55, 2.80, PAL["white"], PAL["pink_ec"], "Risk", "13 Tasks", title_size=13, title_col=PAL["pink_dk"])


def build_slide3(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(sl, "Fig. 3a · Audio-Visual Fusion & Dual Heads")
    add_card(sl, 0.40, 1.15, 12.50, 5.55, PAL["bg"], PAL["border"], lw=1.0)
    add_card(sl, 0.70, 1.65, 1.75, 1.85, PAL["white"], PAL["green_ec"], "Video", "8 FPS", title_size=13, title_col=PAL["green_dk"])
    add_card(sl, 0.70, 4.25, 1.75, 1.85, PAL["white"], PAL["orange_ec"], "Audio", "16 kHz", title_size=13, title_col=PAL["orange_dk"])
    add_arrow(sl, 2.55, 2.45, 0.32, 0.28)
    add_arrow(sl, 2.55, 5.05, 0.32, 0.28)

    add_card(sl, 2.98, 1.65, 2.00, 1.85, PAL["green_bg"], PAL["green_ec"], "FaVoR-V", title_size=15)
    add_card(sl, 2.98, 4.25, 2.00, 1.85, PAL["orange_bg"], PAL["orange_ec"], "FaVoR-A", title_size=15)
    add_arrow(sl, 5.08, 2.45, 0.30, 0.26)
    add_arrow(sl, 5.08, 5.05, 0.30, 0.26)

    add_token_bar(sl, 5.48, 1.72, 0.28, 1.70, 6, PAL["green_bg"], PAL["green_dk"])
    add_token_bar(sl, 5.48, 4.32, 0.28, 1.70, 6, PAL["orange_bg"], PAL["orange_dk"])
    add_arrow(sl, 5.88, 3.72, 0.32, 0.28)

    add_card(sl, 6.32, 1.72, 1.25, 4.30, PAL["pink_bg"], PAL["pink_ec"], "V-A\nAdapter", title_size=14)
    add_arrow(sl, 7.68, 3.72, 0.32, 0.28)
    add_token_bar(sl, 8.10, 2.05, 0.30, 3.65, 8, PAL["pink_bg"], PAL["pink_dk"])

    add_arrow(sl, 8.55, 2.50, 0.38, 0.28, PAL["green_dk"])
    add_arrow(sl, 8.55, 5.00, 0.38, 0.28, PAL["pink_dk"])
    add_card(sl, 9.05, 1.65, 1.60, 1.85, PAL["green_bg"], PAL["green_ec"], "Linear", title_size=13)
    add_card(sl, 9.05, 4.25, 1.60, 1.85, PAL["purple_bg"], PAL["purple_ec"], "MIL (×8)", title_size=13)
    add_arrow(sl, 10.75, 2.45, 0.30, 0.26, PAL["green_dk"])
    add_arrow(sl, 10.75, 5.05, 0.30, 0.26, PAL["pink_dk"])
    add_card(sl, 11.15, 1.65, 1.50, 1.85, PAL["white"], PAL["green_ec"], "Affective", "15 Tasks", title_size=12, title_col=PAL["green_dk"])
    add_card(sl, 11.15, 4.25, 1.50, 1.85, PAL["white"], PAL["pink_ec"], "Clinical", "13 Tasks", title_size=12, title_col=PAL["pink_dk"])


def build_slide4(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(sl, "Fig. 5 · FaVoR-VA (v2_p2_30k) Core Architecture — 4 Innovations")
    # Top strip: Innovation 4 (Balanced Sampling + 2-Stage Unfreeze + Anchor)
    add_card(sl, 0.35, 0.78, 12.60, 1.48, rgb("#FCFEFC"), PAL["border"], lw=0.9)
    add_card(sl, 0.50, 0.96, 2.35, 1.12, PAL["white"], PAL["orange_ec"], "④ Balanced Sampling", "Domain-Balanced", title_size=10.5, sub_size=8.5, title_col=PAL["orange_dk"])
    add_arrow(sl, 2.92, 1.40, 0.26, 0.22, PAL["orange_dk"])
    add_card(sl, 3.24, 0.96, 1.75, 1.12, PAL["blue_bg"], PAL["blue_ec"], "Phase 1", "Freeze V/A · Adapter", title_size=10.5, sub_size=8.2, title_col=PAL["blue_dk"])
    add_arrow(sl, 5.05, 1.40, 0.26, 0.22, PAL["orange_dk"])
    add_card(sl, 5.38, 0.96, 1.85, 1.12, PAL["pink_bg"], PAL["pink_ec"], "Phase 2 (30k)", "Unfreeze + Layer LR", title_size=10.5, sub_size=8.2, title_col=PAL["pink_dk"])
    add_arrow(sl, 7.30, 1.40, 0.28, 0.22, PAL["orange_dk"])
    add_card(sl, 7.66, 0.96, 1.25, 1.12, PAL["green_bg"], PAL["green_ec"], "V₀ (Lock)", title_size=10.5)
    add_card(sl, 9.02, 0.96, 1.25, 1.12, PAL["orange_bg"], PAL["orange_ec"], "A₀ (Lock)", title_size=10.5)
    add_arrow(sl, 10.34, 1.40, 0.26, 0.22, PAL["orange_dk"])
    add_card(sl, 10.66, 0.96, 2.15, 1.12, rgb("#FFF3D6"), PAL["orange_ec"], "Anchor Fidelity", "Prevents V/A forgetting", title_size=10.5, sub_size=8.2, title_col=PAL["orange_dk"])

    # Main panel: Innovations 1, 2, 3
    add_card(sl, 0.35, 2.40, 12.60, 4.88, rgb("#FDFBFC"), PAL["border"], lw=0.9)
    # Col 1: Staggered Mask + Modality Drop + EMA Target
    add_card(sl, 0.50, 2.60, 2.25, 2.00, PAL["white"], PAL["green_ec"], "② Misaligned Mask", "Global (6s) + Local (4×2s)\nModality Dropout", title_size=10.5, sub_size=8.5, title_col=PAL["green_dk"])
    add_card(sl, 0.50, 5.00, 2.25, 2.05, PAL["blue_bg"], PAL["blue_ec"], "EMA Target Branch", "Clean Global View\nstop-gradient", title_size=10.5, sub_size=8.5, title_col=PAL["blue_dk"])
    # Col 2: Multi-layer + 2D Gauss / VAD Compression
    add_arrow(sl, 2.82, 3.25, 0.24, 0.22)
    add_arrow(sl, 2.82, 4.15, 0.24, 0.22)
    add_card(sl, 3.12, 2.65, 1.45, 1.15, PAL["green_bg"], PAL["green_ec"], "FaVoR-V", "Σ wₗ Layer l", title_size=11.5, sub_size=8.2)
    add_card(sl, 3.12, 3.98, 1.45, 1.15, PAL["orange_bg"], PAL["orange_ec"], "FaVoR-A", "Σ wₗ Layer l", title_size=11.5, sub_size=8.2)
    add_arrow(sl, 4.62, 3.12, 0.22, 0.20)
    add_arrow(sl, 4.62, 4.45, 0.22, 0.20)
    add_card(sl, 4.88, 2.65, 1.55, 1.15, PAL["white"], PAL["green_ec"], "① 2D Gauss Q", "Ortho Cross-Attn", title_size=10.2, sub_size=8.0, title_col=PAL["green_dk"])
    add_card(sl, 4.88, 3.98, 1.55, 1.15, PAL["white"], PAL["orange_ec"], "① VAD Query", "Energy-Guided", title_size=10.2, sub_size=8.0, title_col=PAL["orange_dk"])
    # Col 3: Token bars + V-A Adapter
    add_token_bar(sl, 6.55, 2.68, 0.22, 1.08, 5, PAL["green_bg"], PAL["green_dk"])
    add_token_bar(sl, 6.55, 4.02, 0.22, 1.08, 5, PAL["orange_bg"], PAL["orange_dk"])
    add_arrow(sl, 6.82, 3.78, 0.24, 0.22)
    add_card(sl, 7.12, 2.65, 0.85, 2.48, PAL["pink_bg"], PAL["pink_ec"], "V-A\nAdapter", title_size=11)
    add_arrow(sl, 8.02, 3.78, 0.24, 0.22)
    add_token_bar(sl, 8.32, 2.92, 0.24, 1.95, 7, PAL["pink_bg"], PAL["pink_dk"])
    # Col 4: Multi-Scale Anti-Collapse SSL + Physical Priors
    add_arrow(sl, 8.64, 3.55, 0.30, 0.22, PAL["blue_dk"])
    add_arrow(sl, 8.64, 4.45, 0.30, 0.22, rgb("#2B7A7A"))
    add_card(sl, 9.02, 2.60, 3.75, 2.05, PAL["blue_bg"], PAL["blue_ec"], "② Multi-Scale & Anti-Collapse SSL", "Global-Local + Token Inv. · Dual-Level SIGReg", title_size=10.8, sub_size=8.6, title_col=PAL["blue_dk"])
    add_card(sl, 9.02, 4.92, 3.75, 2.12, rgb("#DDF2F2"), rgb("#5BA8A8"), "③ Physical Prior Guidance", "Facial Geometry (Landmarks) · Vocal Prosody (F0/Energy)", title_size=10.8, sub_size=8.6, title_col=rgb("#2B7A7A"))


def build_slide5(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(sl, "Visual Element Library · BioRender & Local Clinical Assets")
    assets = [
        ("BioRender: AV Capture", ELEM_DIR / "elem_capture_scene.png", 0.45, 1.05, 6.0, 2.85),
        ("BioRender: Downstream Tasks", ELEM_DIR / "elem_clinical_tasks.png", 6.85, 1.05, 6.0, 2.85),
        ("AV Reading (采集v3)", LOCAL_MAT / "采集v3.png", 0.45, 4.20, 3.9, 2.85),
        ("Clinical Interview (面诊v3)", LOCAL_MAT / "面诊v3.png", 4.70, 4.20, 3.9, 2.85),
        ("Self-Report (自评量表v5)", LOCAL_MAT / "自评量表v5.png", 8.95, 4.20, 3.9, 2.85),
    ]
    for lbl, p, x, y, w, h in assets:
        add_card(sl, x, y, w, h, PAL["white"], PAL["border"], lw=0.8)
        add_pic_fit(sl, p, x + 0.10, y + 0.08, w - 0.20, h - 0.50)
        add_card(sl, x + 0.10, y + h - 0.38, w - 0.20, 0.32, PAL["bg"], PAL["bg"], "", lbl, sub_size=9.5)


def main():
    ELEM_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    build_slide1(prs)
    build_slide2(prs)
    build_slide3(prs)
    build_slide4(prs)
    build_slide5(prs)
    prs.save(str(OUT_PPTX))
    print("saved", OUT_PPTX)


if __name__ == "__main__":
    main()
