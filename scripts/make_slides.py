#!/usr/bin/env python3
"""Generate the BrightSmile AI lightning-talk deck.

Run:
    python scripts/make_slides.py

Output:
    presentation.pptx in the project root.
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation.pptx"
SCREENSHOT = ROOT / "assets" / "brightsmile_side_by_side_crop.png"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


# Apple-adjacent product palette: quiet, high contrast, one luminous accent.
INK = RGBColor(8, 10, 14)
INK_2 = RGBColor(16, 19, 26)
INK_3 = RGBColor(31, 36, 46)
WHITE = RGBColor(255, 255, 255)
MIST = RGBColor(242, 246, 248)
SOFT = RGBColor(198, 208, 216)
MUTED = RGBColor(132, 145, 156)
CYAN = RGBColor(82, 207, 232)
MINT = RGBColor(94, 222, 167)
CORAL = RGBColor(255, 112, 97)
VIOLET = RGBColor(158, 142, 255)
AMBER = RGBColor(246, 183, 77)

FONT = "Helvetica Neue"


def slide(bg=INK):
    sl = prs.slides.add_slide(BLANK)
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = bg
    return sl


def shape(sl, kind, x, y, w, h, fill, line=None, width=1.0):
    sh = sl.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(width)
    return sh


def rect(sl, x, y, w, h, fill, line=None, radius=True, width=1.0):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    return shape(sl, kind, x, y, w, h, fill, line, width)


def text(
    sl,
    body,
    x,
    y,
    w,
    h,
    size=18,
    color=WHITE,
    bold=False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    font=FONT,
    tracking=False,
):
    box = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = body
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    if tracking:
        r.font._element.set("spc", "14000")
    return box


def multi(sl, lines, x, y, w, h, default_size=18, default_color=WHITE, gap=7):
    box = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.word_wrap = True
    for i, item in enumerate(lines):
        if isinstance(item, str):
            body, size, color, bold = item, default_size, default_color, False
        else:
            body = item[0]
            size = item[1] if len(item) > 1 else default_size
            color = item[2] if len(item) > 2 else default_color
            bold = item[3] if len(item) > 3 else False
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(0 if i == 0 else gap)
        r = p.add_run()
        r.text = body
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def eyebrow(sl, label, light=False):
    c = CYAN if not light else RGBColor(23, 109, 129)
    text(sl, label.upper(), 0.68, 0.52, 5.0, 0.25, size=9, color=c, bold=True, tracking=True)


def title(sl, body, y=0.82, light=False, size=42):
    color = INK if light else WHITE
    box_height = 1.08 + body.count("\n") * 0.64
    return text(sl, body, 0.68, y, 11.8, box_height, size=size, color=color, bold=True)


def hairline(sl, y, light=False):
    c = RGBColor(224, 230, 235) if light else INK_3
    rect(sl, 0.68, y, 11.95, 0.012, c, radius=False)


def pill(sl, body, x, y, w, fill, color=WHITE):
    rect(sl, x, y, w, 0.36, fill)
    return text(sl, body, x + 0.14, y + 0.07, w - 0.28, 0.18, size=10, color=color, bold=True, align=PP_ALIGN.CENTER)


def metric_pair(sl, label, full, base, delta, x, y, accent):
    text(sl, label, x, y, 3.0, 0.28, size=12, color=MUTED, bold=True)
    text(sl, full, x, y + 0.34, 2.0, 0.62, size=33, color=INK, bold=True)
    text(sl, "Full system", x, y + 0.96, 1.2, 0.18, size=9, color=MUTED, bold=True)
    text(sl, base, x + 2.08, y + 0.48, 1.2, 0.38, size=18, color=MUTED, bold=True)
    text(sl, "Baseline", x + 2.1, y + 0.96, 1.0, 0.18, size=9, color=MUTED, bold=True)
    rect(sl, x, y + 1.3, 3.1, 0.06, RGBColor(224, 229, 232), radius=False)
    rect(sl, x, y + 1.3, 2.55, 0.06, accent, radius=False)
    text(sl, delta, x, y + 1.49, 3.0, 0.28, size=11, color=accent, bold=True)


# Slide 1
sl = slide(INK)
shape(sl, MSO_SHAPE.OVAL, 8.8, -1.2, 5.2, 5.2, RGBColor(18, 92, 108))
shape(sl, MSO_SHAPE.OVAL, 9.58, -0.38, 3.65, 3.65, INK)
shape(sl, MSO_SHAPE.OVAL, 10.25, 0.16, 2.25, 2.25, CYAN)
shape(sl, MSO_SHAPE.OVAL, 10.73, 0.62, 1.26, 1.26, INK)

text(sl, "BrightSmile AI", 0.72, 1.13, 9.1, 0.78, size=56, bold=True)
text(sl, "Reads hesitation. Grounds facts.\nBooks only when the buyer is ready.", 0.76, 2.04, 8.7, 1.15, size=27, color=MIST)
text(sl, "Emotion-aware customer service agent for a teeth-whitening clinic", 0.78, 3.62, 8.9, 0.34, size=15, color=SOFT)
rect(sl, 0.78, 4.36, 4.55, 0.58, RGBColor(18, 22, 30), line=INK_3)
text(sl, "One workflow: first inquiry -> appointment-ready lead", 1.0, 4.55, 4.1, 0.18, size=11, color=CYAN, bold=True, align=PP_ALIGN.CENTER)
text(sl, "JHU Generative AI Final Project  |  Lightning Presentation", 0.78, 6.85, 7.0, 0.24, size=12, color=MUTED)

rect(sl, 8.35, 3.68, 3.8, 2.2, RGBColor(246, 249, 250), line=RGBColor(70, 78, 88), width=0.7)
text(sl, "Visitor", 8.63, 4.0, 0.8, 0.2, size=9, color=MUTED, bold=True)
rect(sl, 8.62, 4.27, 2.62, 0.45, RGBColor(229, 236, 240))
text(sl, "That feels expensive...", 8.82, 4.42, 2.18, 0.14, size=9, color=INK, align=PP_ALIGN.CENTER)
text(sl, "BrightSmile AI", 8.63, 4.95, 1.4, 0.2, size=9, color=RGBColor(23, 109, 129), bold=True)
rect(sl, 8.62, 5.18, 2.96, 0.45, RGBColor(214, 249, 252))
text(sl, "I get it. Here is the value...", 8.82, 5.33, 2.52, 0.14, size=9, color=INK, align=PP_ALIGN.CENTER)


# Slide 2
sl = slide(MIST)
eyebrow(sl, "01 / Context and problem", light=True)
title(sl, "The job is not answering routine questions.\nIt is guiding a nervous buyer.", y=0.86, light=True, size=38)
hairline(sl, 2.15, light=True)

text(sl, "A prompt-only bot treats every message like a lookup.", 0.75, 2.64, 6.0, 0.3, size=19, color=INK)
multi(sl, [
    ("Misses emotion", 17, INK, True),
    ("'That seems expensive' needs empathy and value reinforcement, not a price dump.", 13, MUTED, False),
    ("Invents unsupported facts", 17, INK, True),
    ("Baseline responses drift into made-up packages, discounts, or policies.", 13, MUTED, False),
    ("Asks too soon", 17, INK, True),
    ("Lead capture before trust feels pushy and loses the conversion moment.", 13, MUTED, False),
], 0.78, 3.2, 5.6, 2.6, gap=6)

rect(sl, 7.18, 2.68, 4.92, 2.85, WHITE, line=RGBColor(221, 228, 232))
text(sl, "NARROW SCOPE", 7.55, 3.0, 1.8, 0.18, size=8, color=MUTED, bold=True, tracking=True)
text(sl, "One user", 7.55, 3.44, 1.9, 0.24, size=16, color=INK, bold=True)
text(sl, "small merchant / dental whitening clinic", 9.25, 3.45, 2.4, 0.22, size=12, color=MUTED)
text(sl, "One workflow", 7.55, 4.1, 1.9, 0.24, size=16, color=INK, bold=True)
text(sl, "visitor question -> booked appointment", 9.25, 4.11, 2.55, 0.22, size=12, color=MUTED)
text(sl, "One baseline", 7.55, 4.76, 1.9, 0.24, size=16, color=INK, bold=True)
text(sl, "same model, prompt-only chatbot", 9.25, 4.77, 2.55, 0.22, size=12, color=MUTED)

text(sl, "Business risk: wrong tone + wrong facts = lost trust before booking.", 0.78, 6.63, 10.6, 0.32, size=18, color=INK, bold=True)


# Slide 3
sl = slide(INK)
eyebrow(sl, "02 / Solution and design")
title(sl, "Same model.\nBetter workflow.", y=0.86, size=46)
text(sl, "The system wraps the same language model in a service process: read the customer, ground the answer, choose the next move.", 0.78, 2.55, 8.8, 0.48, size=16, color=SOFT)

steps = [
    ("1", "Emotion + intent", "What is the buyer feeling and trying to do?", CYAN),
    ("2", "Clinic knowledge retrieval", "Find the facts before generating.", MINT),
    ("3", "Strategy + service playbook", "Answer, reassure, hand off, or nudge.", VIOLET),
    ("4", "Constrained response", "Tone, facts, and lead capture rules.", AMBER),
]
for i, (num, head, body, color) in enumerate(steps):
    x = 0.82 + i * 3.04
    rect(sl, x, 3.45, 2.58, 2.1, RGBColor(15, 18, 24), line=INK_3)
    shape(sl, MSO_SHAPE.OVAL, x + 0.18, 3.74, 0.44, 0.44, color)
    text(sl, num, x + 0.18, 3.86, 0.44, 0.12, size=10, color=INK, bold=True, align=PP_ALIGN.CENTER)
    text(sl, head, x + 0.18, 4.28, 2.1, 0.5, size=15, color=WHITE, bold=True)
    text(sl, body, x + 0.18, 4.88, 2.04, 0.58, size=11, color=SOFT)
    if i < 3:
        text(sl, "->", x + 2.72, 4.34, 0.3, 0.22, size=16, color=MUTED, bold=True, align=PP_ALIGN.CENTER)

rect(sl, 0.82, 6.2, 5.28, 0.54, RGBColor(18, 22, 30), line=INK_3)
text(sl, "Lead capture waits until enough contact details are collected", 1.0, 6.39, 4.9, 0.14, size=11, color=MINT, bold=True, align=PP_ALIGN.CENTER)
rect(sl, 6.42, 6.2, 5.78, 0.54, RGBColor(18, 22, 30), line=INK_3)
text(sl, "Human handoff for medical issues, unsupported policies, and low confidence", 6.6, 6.39, 5.42, 0.14, size=11, color=CYAN, bold=True, align=PP_ALIGN.CENTER)


# Slide 4
sl = slide(WHITE)
eyebrow(sl, "03 / Evaluation and results", light=True)
title(sl, "The workflow made the model\nmore trustworthy.", y=0.82, light=True, size=40)
text(sl, "39 labeled customer cases. Same model in both systems. Rubric scored by a stronger model.", 0.78, 2.26, 9.8, 0.28, size=14, color=MUTED)
hairline(sl, 2.62, light=True)

metric_pair(sl, "Facts supported by clinic materials", "94.9%", "69.2%", "+25.7 percentage points", 0.78, 3.0, CYAN)
metric_pair(sl, "Relevant clinic facts found", "87.2%", "15.4%", "+71.8 percentage points", 4.95, 3.0, MINT)
metric_pair(sl, "Right moment to ask for contact info", "94.9%", "82.1%", "+12.8 percentage points", 9.0, 3.0, VIOLET)

rect(sl, 0.78, 5.72, 11.75, 0.72, RGBColor(247, 249, 250), line=RGBColor(225, 231, 235))
text(sl, "Honest failure mode", 1.02, 5.96, 2.2, 0.18, size=12, color=INK, bold=True)
text(sl, "Strategy appropriateness landed at 69.2% against a 75% target; most misses were timing or adjacent strategy choices.", 3.05, 5.96, 8.8, 0.18, size=12, color=MUTED)
text(sl, "Trust boundary: human review stays required for medical questions, unsupported prices or policies, and knowledge-base updates.", 0.78, 6.75, 11.0, 0.24, size=13, color=INK, bold=True)


# Slide 5
sl = slide(INK)
eyebrow(sl, "04 / Artifact snapshot")
title(sl, "Actual app comparison.", y=0.83, size=42)
text(sl, "One customer question enters both systems. The full system uses clinic materials; the baseline answers from memory.", 0.78, 1.93, 10.8, 0.28, size=15, color=SOFT)

if SCREENSHOT.exists():
    sl.shapes.add_picture(str(SCREENSHOT), Inches(1.92), Inches(2.42), width=Inches(9.5))
else:
    rect(sl, 0.78, 2.42, 11.78, 4.5, RGBColor(238, 243, 246), line=RGBColor(77, 87, 98))
    text(sl, "Screenshot missing: run the app and save assets/brightsmile_side_by_side_crop.png", 1.1, 4.45, 11.0, 0.3, size=16, color=INK)

rect(sl, 0.78, 6.95, 3.16, 0.34, RGBColor(18, 22, 30), line=INK_3)
text(sl, "Run command: streamlit run app.py", 0.94, 7.05, 2.86, 0.1, size=9, color=CYAN, bold=True, align=PP_ALIGN.CENTER)
text(sl, "Main takeaway: reliability came from workflow design around the model, not from using a bigger model.", 4.35, 7.02, 7.7, 0.14, size=11, color=SOFT)


prs.save(OUT)
print(f"Saved -> {OUT}")
