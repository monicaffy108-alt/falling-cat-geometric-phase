#!/usr/bin/env python3
"""Generate a professional PDF version of the falling cat paper."""

import os
import re
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak,
    KeepTogether, Table, TableStyle, HRFlowable
)
from reportlab.lib import colors
from PIL import Image as PILImage

# ─── Constants ────────────────────────────────────────────────────────────────
PAGE_SIZE = letter
PAGE_WIDTH, PAGE_HEIGHT = PAGE_SIZE
TOP_MARGIN = 0.9 * inch
BOTTOM_MARGIN = 0.9 * inch
LEFT_MARGIN = 0.9 * inch
RIGHT_MARGIN = 0.9 * inch
CONTENT_WIDTH = PAGE_WIDTH - LEFT_MARGIN - RIGHT_MARGIN
CONTENT_HEIGHT = PAGE_HEIGHT - TOP_MARGIN - BOTTOM_MARGIN
IMAGE_MAX_WIDTH = CONTENT_WIDTH * 0.95
IMAGE_MIN_WIDTH = CONTENT_WIDTH * 0.4
IMAGE_MAX_HEIGHT = CONTENT_HEIGHT * 0.55

PRIMARY = HexColor('#1e3a5f')
ACCENT = HexColor('#2b6cb0')
ACCENT_LIGHT = HexColor('#ebf4ff')
TEXT = HexColor('#1a202c')
TEXT_LIGHT = HexColor('#4a5568')
BORDER = HexColor('#e2e8f0')
CAPTION = HexColor('#718096')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Dash normalization ──────────────────────────────────────────────────────
DASH_REPLACEMENTS = {
    '\u2010': '-', '\u2011': '-', '\u2012': '-',
    '\u2013': '-', '\u2014': '-', '\u2015': '-',
    '\u2212': '-', '\u00ad': '-',
}

def normalize_text(text):
    for old, new in DASH_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text

# ─── Styles ───────────────────────────────────────────────────────────────────
def get_styles():
    s = {}
    s['title'] = ParagraphStyle(
        'Title', fontName='Times-Bold', fontSize=22, leading=28,
        textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=6,
    )
    s['subtitle'] = ParagraphStyle(
        'Subtitle', fontName='Times-Italic', fontSize=14, leading=19,
        textColor=TEXT_LIGHT, alignment=TA_CENTER, spaceAfter=4,
    )
    s['venue'] = ParagraphStyle(
        'Venue', fontName='Times-Italic', fontSize=11, leading=15,
        textColor=ACCENT, alignment=TA_CENTER, spaceAfter=24,
    )
    s['abstract_label'] = ParagraphStyle(
        'AbstractLabel', fontName='Times-Bold', fontSize=11, leading=14,
        textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=4, spaceBefore=6,
    )
    s['abstract'] = ParagraphStyle(
        'Abstract', fontName='Times-Roman', fontSize=10, leading=14.5,
        textColor=TEXT, alignment=TA_JUSTIFY, leftIndent=24, rightIndent=24,
        spaceAfter=6,
    )
    s['keywords'] = ParagraphStyle(
        'Keywords', fontName='Times-Italic', fontSize=9.5, leading=13,
        textColor=TEXT_LIGHT, alignment=TA_LEFT, leftIndent=24, rightIndent=24,
        spaceAfter=20,
    )
    s['h1'] = ParagraphStyle(
        'H1', fontName='Times-Bold', fontSize=14, leading=18,
        textColor=PRIMARY, spaceBefore=18, spaceAfter=8,
    )
    s['h2'] = ParagraphStyle(
        'H2', fontName='Times-Bold', fontSize=12, leading=16,
        textColor=ACCENT, spaceBefore=14, spaceAfter=6,
    )
    s['body'] = ParagraphStyle(
        'Body', fontName='Times-Roman', fontSize=10.5, leading=15.5,
        textColor=TEXT, alignment=TA_JUSTIFY, spaceAfter=8,
    )
    s['caption'] = ParagraphStyle(
        'Caption', fontName='Times-Italic', fontSize=9, leading=12.5,
        textColor=CAPTION, alignment=TA_CENTER, spaceBefore=4, spaceAfter=14,
    )
    s['ref'] = ParagraphStyle(
        'Ref', fontName='Times-Roman', fontSize=9.5, leading=13.5,
        textColor=TEXT, alignment=TA_LEFT, spaceAfter=6,
        leftIndent=18, firstLineIndent=-18,
    )
    s['appendix'] = ParagraphStyle(
        'Appendix', fontName='Times-Roman', fontSize=10, leading=14,
        textColor=TEXT_LIGHT, alignment=TA_LEFT, spaceAfter=4,
    )
    return s

# ─── Helpers ──────────────────────────────────────────────────────────────────
def safe_image(path):
    """Create a properly sized reportlab Image from a file path."""
    full_path = os.path.join(BASE_DIR, path) if not os.path.isabs(path) else path
    pil_img = PILImage.open(full_path)
    orig_w_px, orig_h_px = pil_img.size
    dpi_x, dpi_y = pil_img.info.get('dpi', (72, 72))
    orig_w_pt = orig_w_px / dpi_x * 72
    orig_h_pt = orig_h_px / dpi_y * 72

    display_w = max(min(orig_w_pt, IMAGE_MAX_WIDTH), IMAGE_MIN_WIDTH)
    scale = display_w / orig_w_pt
    display_h = orig_h_pt * scale

    if display_h > IMAGE_MAX_HEIGHT:
        display_h = IMAGE_MAX_HEIGHT
        display_w = display_w * (IMAGE_MAX_HEIGHT / (orig_h_pt * scale))

    img = Image(full_path, width=display_w, height=display_h)
    img.hAlign = 'CENTER'
    return img

KEEP_TOGETHER_THRESHOLD = CONTENT_HEIGHT * 0.5

def add_figure(story, image_path, caption_text, styles):
    img = safe_image(image_path)
    caption = Paragraph(normalize_text(caption_text), styles['caption'])
    block_h = img.drawHeight + 30
    if block_h <= KEEP_TOGETHER_THRESHOLD:
        story.append(KeepTogether([img, caption]))
    else:
        img.keepWithNext = True
        story.append(img)
        story.append(caption)

def section_divider():
    return HRFlowable(width="100%", thickness=0.5, color=BORDER,
                      spaceBefore=10, spaceAfter=10)

def title_divider():
    return HRFlowable(width="40%", thickness=2, color=ACCENT,
                      spaceBefore=4, spaceAfter=16, hAlign='CENTER')

# ─── Math handling (simplified: render LaTeX-ish as plain text) ───────────────
def process_math(text):
    """Replace $$...$$ and $...$ with italicized plain text approximations."""
    # Block math
    text = re.sub(r'\$\$(.+?)\$\$', lambda m: f'<i>{m.group(1)}</i>', text, flags=re.DOTALL)
    # Inline math - be careful not to match $ inside other contexts
    text = re.sub(r'(?<!\$)\$([^$\n]+?)\$(?!\$)', lambda m: f'<i>{m.group(1)}</i>', text)
    return text

def md_to_html(text):
    """Convert simple markdown to reportlab-compatible HTML."""
    text = normalize_text(text)
    text = process_math(text)
    # Bold
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # Italic
    text = re.sub(r'(?<!\*)\*([^*\n]+?)\*(?!\*)', r'<i>\1</i>', text)
    # Code
    text = re.sub(r'`([^`]+)`', r'<font face="Courier">\1</font>', text)
    # Subscripts for chemical/math notation
    text = re.sub(r'_(\d+)', r'<sub>\1</sub>', text)
    return text

# ─── Page decorations ─────────────────────────────────────────────────────────
def header_footer(canvas, doc):
    canvas.saveState()
    # Header line
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(0.5)
    canvas.line(LEFT_MARGIN, PAGE_HEIGHT - TOP_MARGIN + 18,
                PAGE_WIDTH - RIGHT_MARGIN, PAGE_HEIGHT - TOP_MARGIN + 18)
    # Header text
    canvas.setFont('Times-Italic', 8)
    canvas.setFillColor(TEXT_LIGHT)
    canvas.drawString(LEFT_MARGIN, PAGE_HEIGHT - TOP_MARGIN + 8,
                      "Min-Model Analysis of the Falling Cat Problem")
    canvas.drawRightString(PAGE_WIDTH - RIGHT_MARGIN, PAGE_HEIGHT - TOP_MARGIN + 8,
                           f"Page {doc.page}")
    # Footer
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(LEFT_MARGIN, BOTTOM_MARGIN - 12,
                PAGE_WIDTH - RIGHT_MARGIN, BOTTOM_MARGIN - 12)
    canvas.setFont('Times-Roman', 8)
    canvas.setFillColor(TEXT_LIGHT)
    canvas.drawCentredString(PAGE_WIDTH / 2, BOTTOM_MARGIN - 22,
                             "Open Science Hackathon 2026")
    canvas.restoreState()

def first_page(canvas, doc):
    """No header/footer on first page."""
    pass

# ─── Build PDF ────────────────────────────────────────────────────────────────
def build_paper_pdf(output_path):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=PAGE_SIZE,
        leftMargin=LEFT_MARGIN,
        rightMargin=RIGHT_MARGIN,
        topMargin=TOP_MARGIN,
        bottomMargin=BOTTOM_MARGIN,
        title="Min-Model Analysis of the Falling Cat Problem",
        author="Open Science Hackathon 2026",
    )
    styles = get_styles()
    story = []

    # ── Title Page Area ────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.8 * inch))
    story.append(Paragraph("Min-Model Analysis of the Falling Cat Problem:",
                           styles['title']))
    story.append(Paragraph("From Geometric Phase Theory to Quadruped Robot Righting",
                           styles['subtitle']))
    story.append(title_divider())
    story.append(Paragraph("Open Science Hackathon 2026 Project", styles['venue']))

    # Abstract
    story.append(Paragraph("ABSTRACT", styles['abstract_label']))
    abstract_text = (
        "The falling cat problem — how a cat always lands on its feet despite zero initial "
        "angular momentum — has fascinated physicists for over a century. The geometric phase "
        "framework provides a theoretical foundation, but systematic studies bridging minimal "
        "models, realistic robots, and trajectory optimization remain scarce. We present a "
        "comprehensive analysis using progressively more complex models, from a 2D planar "
        "quadruped to a 3D Mini-Cheetah-inspired robot with spine joints, all simulated in "
        "MuJoCo. We verify the geometric phase theory in a 2D planar quadruped model "
        "(R² = 0.92 for area scaling), discover a \"paddle\" gait in 3D generating ~2° roll "
        "rotation per cycle, demonstrate that a single spine joint improves pitch righting by "
        "94×, and achieve 13.3° of pitch rotation per cycle via trajectory optimization (177% "
        "improvement over sinusoidal baseline). These results connect three classic studies — "
        "Kane &amp; Scher (1969), the Square Cat model, and the Mini Cheetah robot — into a "
        "coherent picture of geometric-phase-based self-righting."
    )
    story.append(Paragraph(normalize_text(abstract_text), styles['abstract']))
    story.append(Paragraph(
        "<b>Keywords:</b> falling cat problem, geometric phase, nonholonomic systems, "
        "quadruped robots, trajectory optimization, MuJoCo simulation",
        styles['keywords']
    ))

    story.append(section_divider())

    # ── 1. Introduction ───────────────────────────────────────────────────────
    story.append(Paragraph("1. Introduction", styles['h1']))
    story.append(Paragraph(md_to_html(
        "The ability of falling cats to land on their feet has captivated scientists since the "
        "19th century, when Étienne-Jules Marey first documented the phenomenon with "
        "chronophotography [Marey, 1894]. What makes this behavior so puzzling is that the cat "
        "begins and ends with zero angular velocity, yet somehow manages to reorient its body "
        "by 180° — seemingly defying the conservation of angular momentum. The resolution, of "
        "course, is that the cat is not a rigid body: by deforming its shape in a systematic "
        "way, it can achieve net reorientation while maintaining zero total angular momentum "
        "at every instant."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "This phenomenon, now understood through the framework of <b>geometric phase</b> "
        "(or holonomy), has deep connections to gauge theory, classical mechanics, and control "
        "theory. Three foundational papers anchor our understanding:"
    ), styles['body']))

    # Three foundational papers as a styled table
    papers_data = [
        [Paragraph("<b>Kane &amp; Scher (1969)</b><br/><font size=9>Two-body model</font>",
                   ParagraphStyle('p1', fontName='Times-Roman', fontSize=10, leading=13,
                                  textColor=PRIMARY, alignment=TA_CENTER)),
         Paragraph("Proposed the first convincing dynamical model: two rigid cylinders "
                   "connected by a universal joint. By alternately tucking and extending "
                   "front and back halves, the \"cat\" achieves net rotation due to "
                   "differing moments of inertia.",
                   ParagraphStyle('p1b', fontName='Times-Roman', fontSize=9.5, leading=13,
                                  textColor=TEXT, alignment=TA_LEFT))],
        [Paragraph("<b>Shapere &amp; Wilczek (1989)</b><br/><font size=9>Square Cat model</font>",
                   ParagraphStyle('p2', fontName='Times-Roman', fontSize=10, leading=13,
                                  textColor=PRIMARY, alignment=TA_CENTER)),
         Paragraph("Developed the \"Square Cat\" — a minimal model with two rectangular bobs "
                   "connected by a joint with bend and twist DOF. Derived an analytical "
                   "curvature tensor, proving that rotation scales with shape-space area.",
                   ParagraphStyle('p2b', fontName='Times-Roman', fontSize=9.5, leading=13,
                                  textColor=TEXT, alignment=TA_LEFT))],
        [Paragraph("<b>Kurtz et al. (2022)</b><br/><font size=9>Mini Cheetah robot</font>",
                   ParagraphStyle('p3', fontName='Times-Roman', fontSize=10, leading=13,
                                  textColor=PRIMARY, alignment=TA_CENTER)),
         Paragraph("Demonstrated the first hardware implementation on the Mini Cheetah robot. "
                   "Using DDP for offline trajectory optimization and a neural network \"reflex\" "
                   "policy, they achieved 90° of pitch righting from a 10-foot fall.",
                   ParagraphStyle('p3b', fontName='Times-Roman', fontSize=9.5, leading=13,
                                  textColor=TEXT, alignment=TA_LEFT))],
    ]
    papers_table = Table(papers_data, colWidths=[1.4 * inch, CONTENT_WIDTH - 1.4 * inch - 12])
    papers_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), ACCENT_LIGHT),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('ROWBACKGROUNDS', (1, 0), (1, -1), [colors.white, HexColor('#f7fafc')]),
    ]))
    story.append(papers_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph(md_to_html(
        "Despite this progress, a systematic study connecting these three perspectives — "
        "minimal models, geometric phase theory, and robotic implementation — within a single "
        "computational framework remains lacking. Questions remain: How does efficiency scale "
        "with model complexity? What is the relative importance of leg motion vs. spinal "
        "flexibility? How much can trajectory optimization improve on simple periodic gaits?"
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "In this work, we address these questions through a bottom-up, progressive-complexity "
        "approach. Starting from a minimal 2D planar quadruped, we systematically add 3D "
        "motion, spinal flexibility, and trajectory optimization, quantifying the contribution "
        "of each component. Our contributions are:"
    ), styles['body']))

    contributions = [
        "Verification of geometric phase in a 2D quadruped model, with quantitative validation "
        "of the area-scaling prediction (R² = 0.92) and the figure-8 cancellation effect, "
        "consistent with the Square Cat model.",
        "Discovery of a \"paddle\" gait in 3D that generates ~2° roll rotation per cycle, with "
        "full verification of geometric phase signatures: angular momentum conservation, "
        "frequency-independent rotation, and linear per-cycle accumulation.",
        "Quantitative evidence that spinal flexibility is the dominant factor in righting "
        "efficiency: adding a single 2-DOF spine joint improves pitch rotation by 94×, "
        "directly validating the Kane &amp; Scher two-body paradigm.",
        "Trajectory optimization of a Mini-Cheetah-inspired model using Fourier parameterization, "
        "achieving 13.3°/cycle pitch rotation — a 177% improvement over sinusoidal baseline.",
    ]
    for i, c in enumerate(contributions):
        story.append(Paragraph(f"<b>{i+1}.</b>&nbsp;&nbsp;{md_to_html(c)}", styles['body']))

    story.append(section_divider())

    # ── 2. Theoretical Background ──────────────────────────────────────────────
    story.append(Paragraph("2. Theoretical Background", styles['h1']))

    story.append(Paragraph("2.1 Geometric Phase and the Falling Cat", styles['h2']))
    story.append(Paragraph(md_to_html(
        "The falling cat problem is a canonical example of a mechanical system with a symmetry. "
        "The configuration space Q can be decomposed as <i>Q = S × G</i>, where S is the "
        "<b>shape space</b> (internal configuration: joint angles, body deformations) and "
        "<i>G = SO(3)</i> is the <b>orientation group</b>."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "The system has a symmetry: rotating the entire body does not change the physics. By "
        "Noether's theorem, this implies conservation of angular momentum. When total angular "
        "momentum is zero, it defines a <b>connection</b> — a horizontal distribution on the "
        "shape space bundle — that tells us how the body must rotate to compensate for a given "
        "shape change while maintaining <i>L = 0</i>."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "The net rotation after traversing a closed loop γ in shape space is the "
        "<b>geometric phase</b> (holonomy). For the planar (SO(2)) case, this simplifies to "
        "Stokes' theorem: the rotation equals the integral of the curvature field over the "
        "enclosed area."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "Key properties: <b>(1)</b> Frequency independence — rotation depends only on the path, "
        "not speed. <b>(2)</b> Area scaling — for small loops, rotation is proportional to "
        "enclosed area. <b>(3)</b> Sign sensitivity — reversing path direction reverses "
        "rotation sign."
    ), styles['body']))

    story.append(Paragraph("2.2 The Kane &amp; Scher Two-Body Model", styles['h2']))
    story.append(Paragraph(md_to_html(
        "Kane and Scher modeled the cat as two identical rigid cylinders connected by a "
        "universal joint. The key insight is that by alternately tucking and extending the "
        "front and rear halves, the cat creates an asymmetry in moments of inertia: the tucked "
        "half (smaller I) rotates faster than the extended half (larger I), and over a full "
        "cycle the asymmetry produces net rotation."
    ), styles['body']))

    story.append(Paragraph("2.3 The Square Cat Model", styles['h2']))
    story.append(Paragraph(md_to_html(
        "Shapere and Wilczek introduced the \"Square Cat\" — a minimal model with two "
        "rectangular bobs connected by a joint with two shape variables (bend α and twist φ). "
        "The curvature tensor can be computed analytically. Key predictions: at least 2 shape "
        "variables are needed, rotation scales with shape-space area for small deformations, "
        "and figure-8 trajectories produce zero net rotation (cancellation)."
    ), styles['body']))

    story.append(Paragraph("2.4 Relation to Our Work", styles['h2']))
    story.append(Paragraph(md_to_html(
        "Our study systematically bridges these theoretical models to a more realistic "
        "quadruped robot. Our <b>2D planar model</b> tests Square Cat predictions with "
        "leg-based shape variables. Our <b>spine-augmented 3D model</b> implements the "
        "Kane &amp; Scher two-body idea. Our <b>Mini Cheetah + optimization</b> connects to "
        "the hardware results of Kurtz et al."
    ), styles['body']))

    story.append(section_divider())

    # ── 3. Methods ─────────────────────────────────────────────────────────────
    story.append(Paragraph("3. Methods", styles['h1']))

    story.append(Paragraph("3.1 Simulation Environment", styles['h2']))
    story.append(Paragraph(md_to_html(
        "All simulations use MuJoCo 4.x with a timestep of 0.002 s. Joints are controlled via "
        "proportional-derivative (PD) control: <i>τ = k<sub>p</sub>(q<sub>des</sub> − q) − "
        "k<sub>d</sub>q̇</i>, where k<sub>p</sub> and k<sub>d</sub> are tuned per model."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "For geometric phase measurements, gravity is set to zero. Body orientation is measured "
        "via quaternion and converted to Euler angles with angle unwrapping. Total angular "
        "momentum is computed by summing spin and orbital contributions over all bodies."
    ), styles['body']))

    story.append(Paragraph("3.2 2D Planar Quadruped Model", styles['h2']))
    story.append(Paragraph(md_to_html(
        "The 2D model consists of a trunk body (2.0 kg, 0.35m × 0.08m) with two legs (front "
        "and back). Each leg has two joints (hip flexion and knee), giving 4 actuated DOF. "
        "The model is constrained to the sagittal (x-z) plane, with pitch as the rotational "
        "degree of freedom."
    ), styles['body']))

    story.append(Paragraph("3.3 3D Quadruped Model", styles['h2']))
    story.append(Paragraph(md_to_html(
        "The 3D model extends to full 3D motion with a single trunk (2.0 kg) and four legs "
        "(FR, FL, BR, BL), each with 3 joints: hip abduction, hip flexion, and knee — 12 "
        "actuated DOF total. The body has full 6 DOF via a free joint."
    ), styles['body']))

    story.append(Paragraph("3.4 Spine-Augmented 3D Model", styles['h2']))
    story.append(Paragraph(md_to_html(
        "To test the Kane &amp; Scher hypothesis, the trunk is split into front and back "
        "segments (1.0 kg each), connected by a spine joint with 2 DOF: spine pitch "
        "(±1.0 rad) and spine roll (±0.5 rad). Front legs attach to the front segment; "
        "back legs to the back segment."
    ), styles['body']))

    story.append(Paragraph("3.5 Mini Cheetah Model", styles['h2']))
    story.append(Paragraph(md_to_html(
        "Inspired by Kurtz et al., a more realistically proportioned model (~3.2 kg total) "
        "with Mini-Cheetah-like limb proportions was created. Same 12-DOF layout but with "
        "smaller, lighter components and stronger actuation."
    ), styles['body']))

    story.append(Paragraph("3.6 Trajectory Optimization", styles['h2']))
    story.append(Paragraph(md_to_html(
        "We use a direct method: each joint trajectory is parameterized as a 3rd-order Fourier "
        "series. Left-right symmetry reduces parameters from 24 to 12. We use "
        "<font face='Courier'>scipy.optimize.minimize</font> with the <font face='Courier'>"
        "trust-constr</font> method. The objective is to maximize pitch rotation after one "
        "cycle, subject to joint angle and torque limits."
    ), styles['body']))

    story.append(section_divider())

    # ── 4. Results ─────────────────────────────────────────────────────────────
    story.append(Paragraph("4. Results", styles['h1']))

    story.append(Paragraph("4.1 2D Planar Model: Geometric Phase Verification", styles['h2']))
    story.append(Paragraph(md_to_html(
        "<b>Rotation vs. Area.</b> We varied elliptical trajectory amplitude from 0.1 to 0.9 rad. "
        "Net pitch rotation per cycle scales approximately linearly with shape-space ellipse "
        "area (R² = 0.92), with average curvature ~1.82 °/rad². This confirms the Square Cat "
        "prediction."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Shape Comparison.</b> Among ellipse, rectangle, diamond, and figure-8 shapes with "
        "comparable areas: the ellipse was most efficient (2.32 °/rad²), followed by rectangle "
        "(1.91) and diamond (1.89). The figure-8 produced approximately zero net rotation "
        "(cancellation), as predicted by theory."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Trajectory Optimization (2D).</b> 3rd-order Fourier + SLSQP optimization found no "
        "significant improvement over the elliptical baseline, consistent with the ellipse "
        "being near-optimal for this model."
    ), styles['body']))

    add_figure(story, "sim/results/06b_phase_analysis.png",
               "Figure 1: 2D geometric phase analysis. (a) Shape comparison showing ellipse "
               "near-optimality. (b) Curvature field visualization. (c) Trajectory optimization "
               "results. Area-scaling relationship with R² = 0.92 confirms the Square Cat "
               "prediction.", styles)

    story.append(Paragraph("4.2 3D Quadruped: Paddle Mode Discovery", styles['h2']))
    story.append(Paragraph(md_to_html(
        "<b>Gait Comparison.</b> Among tuck-twist, wobble, and paddle gaits, the <b>paddle mode</b> "
        "was most effective for roll-axis rotation, producing ~2° per cycle. Each leg traces an "
        "ellipse in (hip abduction, hip flexion) space. Right legs move clockwise and left legs "
        "counterclockwise, with front/back phase-offset by 180°."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Geometric Phase Signatures.</b> We verified three key signatures: "
        "(1) Angular momentum conservation — L<sub>x</sub> std ≈ 0.001 kg·m²/s; "
        "(2) Frequency independence — per-cycle rotation varied by &lt;30% across 0.5–3 Hz; "
        "(3) Linear accumulation — roll angle accumulated approximately linearly over cycles."
    ), styles['body']))

    add_figure(story, "sim/results/07b_3d_paddle_analysis.png",
               "Figure 2: 3D paddle mode analysis. (a) Linear roll accumulation. "
               "(b) Angular momentum conservation. (c) Frequency-independence verification. "
               "(d) Per-cycle rotation consistency. ~2°/cycle confirms geometric phase in 3D.",
               styles)

    story.append(Paragraph("4.3 Spine-Augmented Model: The Kane &amp; Scher Effect", styles['h2']))
    story.append(Paragraph(md_to_html(
        "<b>Pitch Mode.</b> Without spine, leg-only pitch motion produced negligible rotation "
        "(~0.01°/cycle). With the spine joint performing sagittal bending coordinated with leg "
        "motion, pitch rotation increased to ~1.13°/cycle — a <b>94× improvement</b>. This "
        "directly validates the Kane &amp; Scher paradigm: body bending creates moment-of-inertia "
        "asymmetry between front and back halves that drives net rotation."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Roll Mode.</b> Adding the spine joint also improved roll rotation from ~5.5°/cycle "
        "to ~9.1°/cycle (65% improvement). Leg paddling already provides significant roll torque, "
        "but spinal lateral bending adds an additional shape variable that enlarges the "
        "effective loop in shape space."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Interpretation.</b> Real cats have highly flexible spines with dozens of vertebrae. "
        "The fact that adding just one spine joint produces an order-of-magnitude improvement "
        "suggests that spinal flexibility is the primary enabler of the 180° righting ability "
        "of real cats. Leg motion, while helpful, is secondary."
    ), styles['body']))

    add_figure(story, "sim/results/11_spine_analysis.png",
               "Figure 3: Spine-augmented model analysis. Top: pitch mode showing 94× improvement. "
               "Middle: roll mode showing 65% improvement. Bottom: per-cycle rotation summary. "
               "Validates the Kane & Scher two-body paradigm.", styles)

    story.append(Paragraph("4.4 Mini Cheetah + Trajectory Optimization", styles['h2']))
    story.append(Paragraph(md_to_html(
        "<b>Baseline Sinusoidal Gait.</b> The scissor-mode sinusoidal gait produced 4.79° of "
        "pitch rotation per cycle."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Optimized Gait.</b> After trajectory optimization (3rd-order Fourier, 12 variables "
        "with symmetry), the optimized gait produced <b>13.29° of pitch rotation per cycle</b> — "
        "a 177% improvement. The optimization found non-sinusoidal trajectories that better "
        "exploit the curvature field."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Comparison with Kurtz et al.</b> The Mini Cheetah paper reports 90° righting in 0.5s "
        "using DDP. Our 13.3°/cycle at 2–3 Hz gives ~27–40°/s — lower than the 180°/s implied. "
        "The gap is attributed to: DDP handling nonlinear dynamics better, different actuation "
        "properties, contact/landing optimization, and different inertial properties."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Gravity Fall Test.</b> From a 3m fall (~0.78s), the simple sinusoidal gait achieved "
        "only ~20° of rotation — insufficient to right from 90°. The optimized gait would "
        "perform better but would still likely fall short of full 90° righting from 3m."
    ), styles['body']))

    add_figure(story, "sim/results/12_trajopt_ilqr.png",
               "Figure 4: Trajectory optimization results. Top: accumulated rotation comparison. "
               "Middle left: per-cycle rotation bar chart (177% improvement). Middle right: "
               "shape-space trajectories. Bottom: joint trajectory comparisons.", styles)

    add_figure(story, "sim/results/08_gravity_fall.png",
               "Figure 5: Gravity fall righting experiments. Left: height and roll angle during "
               "3m fall. Right: rotation vs. fall height and frequency analysis. Simple gaits "
               "achieve only a few degrees before impact.", styles)

    story.append(section_divider())

    # ── 5. Discussion ──────────────────────────────────────────────────────────
    story.append(Paragraph("5. Discussion", styles['h1']))

    story.append(Paragraph("5.1 Connecting Three Foundational Papers", styles['h2']))
    story.append(Paragraph(md_to_html(
        "<b>Kane &amp; Scher ↔ Spine Model.</b> The 94× improvement in pitch righting from a "
        "single spine joint quantitatively confirms Kane and Scher's core insight: body "
        "deformation is the primary mechanism for self-righting."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Square Cat ↔ 2D + 3D Models.</b> Our 2D results strongly support Square Cat "
        "predictions: linear area-rotation relationship (R² = 0.92), figure-8 cancellation, "
        "and the relative unimportance of shape vs. area. The 3D paddle mode extends this to "
        "higher-dimensional shape spaces."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "<b>Mini Cheetah ↔ Trajectory Optimization.</b> Even a simple direct method nearly "
        "triples the rotation rate of a naive sinusoidal gait. The remaining gap between our "
        "results and DDP-based hardware results suggests more sophisticated methods (DDP, "
        "iLQR, direct collocation) could achieve even higher efficiency."
    ), styles['body']))

    story.append(Paragraph("5.2 Key Findings", styles['h2']))
    findings = [
        "Geometric phase is robustly confirmed across 2D, 3D, spine-augmented, and "
        "Mini-Cheetah-style models. All expected signatures are present.",
        "Spinal flexibility is game-changing. A single spine joint produces a 94× improvement "
        "in pitch righting.",
        "Trajectory optimization nearly triples efficiency, showing significant room for "
        "improvement over simple periodic gaits.",
        "Rigid quadruped righting is fundamentally limited. Full cat-like righting likely "
        "requires both a flexible spine and optimal control.",
    ]
    for i, f in enumerate(findings):
        story.append(Paragraph(f"<b>{i+1}.</b>&nbsp;&nbsp;{md_to_html(f)}", styles['body']))

    story.append(Paragraph("5.3 Limitations", styles['h2']))
    limitations = [
        "Simulation only — no hardware validation.",
        "Simplified PD control rather than full torque/impedance control.",
        "Simple Fourier-basis optimization, less sophisticated than DDP/iLQR.",
        "Single spine joint — real cats have many more vertebrae.",
        "No aerodynamic effects.",
        "No contact or landing optimization.",
    ]
    for i, l in enumerate(limitations):
        story.append(Paragraph(f"•&nbsp;&nbsp;{md_to_html(l)}", styles['body']))

    story.append(Paragraph("5.4 Future Work", styles['h2']))
    future = [
        "Multi-segment spine (3–5 joints) to better approximate real cat flexibility.",
        "DDP/iLQR trajectory optimization for more efficient optimization.",
        "Full 3D optimized righting (roll + pitch + yaw combined).",
        "Hardware validation on a real quadruped platform.",
        "Learning-based approaches (reinforcement learning or imitation of optimized trajectories).",
    ]
    for i, f in enumerate(future):
        story.append(Paragraph(f"•&nbsp;&nbsp;{md_to_html(f)}", styles['body']))

    story.append(section_divider())

    # ── 6. Conclusion ──────────────────────────────────────────────────────────
    story.append(Paragraph("6. Conclusion", styles['h1']))
    story.append(Paragraph(md_to_html(
        "We presented a systematic, minimal-model analysis of the falling cat problem, "
        "progressively adding complexity from a 2D planar quadruped to a spine-augmented 3D "
        "Mini-Cheetah-inspired robot with trajectory optimization. Our results connect three "
        "foundational studies — the Kane &amp; Scher two-body dynamical model, the Square Cat "
        "geometric phase analysis, and the Mini Cheetah robotic implementation — into a "
        "unified picture."
    ), styles['body']))
    story.append(Paragraph(md_to_html(
        "Three key findings emerge: (1) Geometric phase accurately predicts mid-air "
        "reorientation across all model complexities. (2) Spinal flexibility provides "
        "order-of-magnitude improvements in righting efficiency (94× for pitch mode), "
        "validating the Kane &amp; Scher hypothesis. (3) Trajectory optimization can nearly "
        "triple the rotation rate of simple periodic gaits. These results help bridge the gap "
        "between theoretical physics and robotic implementation."
    ), styles['body']))

    story.append(section_divider())

    # ── References ─────────────────────────────────────────────────────────────
    story.append(Paragraph("References", styles['h1']))

    refs = [
        "[1] T. R. Kane and M. P. Scher, \"A dynamical explanation of the falling cat "
        "phenomenon,\" <i>International Journal of Solids and Structures</i>, vol. 5, no. 7, "
        "pp. 663–670, 1969.",
        "[2] A. Shapere and F. Wilczek, \"Gauge kinematics of deformable bodies,\" "
        "<i>American Journal of Physics</i>, vol. 57, no. 6, pp. 514–518, 1989.",
        "[3] V. Kurtz, H. Li, P. M. Wensing, and H. Lin, \"Mini Cheetah, the Falling Cat: "
        "A Case Study in Machine Learning and Trajectory Optimization for Robot Acrobatics,\" "
        "in <i>IEEE International Conference on Robotics and Automation (ICRA)</i>, 2022.",
        "[4] R. Montgomery, \"Gauge theory of the falling cat,\" <i>Fields Institute "
        "Communications</i>, vol. 1, pp. 193–218, 1993.",
        "[5] E. Todorov, T. Erez, and Y. Tassa, \"MuJoCo: A physics engine for model-based "
        "control,\" in <i>IEEE/RSJ International Conference on Intelligent Robots and "
        "Systems (IROS)</i>, 2012.",
        "[6] É.-J. Marey, \"Mécanique animale: Des mouvements que le chat exécute pendant "
        "sa chute,\" <i>Comptes Rendus de l'Académie des Sciences</i>, vol. 119, "
        "pp. 708–710, 1894.",
    ]
    for ref in refs:
        story.append(Paragraph(normalize_text(ref), styles['ref']))

    story.append(section_divider())

    # ── Appendix ───────────────────────────────────────────────────────────────
    story.append(Paragraph("Appendix A: Supplementary Materials", styles['h2']))
    story.append(Paragraph(
        "All simulation code, model files, and results are available in the project repository:",
        styles['appendix']))
    appendix_items = [
        "<b>Models:</b> <font face='Courier'>sim/models/</font> — 2D, 3D, spine, and Mini Cheetah models",
        "<b>Scripts:</b> <font face='Courier'>sim/scripts/</font> — All simulation and analysis scripts",
        "<b>Results:</b> <font face='Courier'>sim/results/</font> — All figure outputs",
        "<b>Research Film:</b> <font face='Courier'>sim/results/research_film_v2.mp4</font> — 32-second video summary",
    ]
    for item in appendix_items:
        story.append(Paragraph(f"•&nbsp;&nbsp;{md_to_html(item)}", styles['appendix']))

    # Build
    doc.build(story, onFirstPage=first_page, onLaterPages=header_footer)
    print(f"PDF generated: {output_path}")

if __name__ == "__main__":
    output = os.path.join(BASE_DIR, "paper.pdf")
    build_paper_pdf(output)
