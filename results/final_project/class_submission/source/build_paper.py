"""Typeset the ten-page seminar paper from paper.md and measured study data."""

import argparse
import json
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
INK, TEAL, GRAY = "#162d39", "#176c63", "#50636a"
TITLE = "Carrier asymmetry and gradient alignment in subliminal transfer"


def load_fonts():
    text = Path("/usr/share/fonts/truetype/liberation2")
    sans = Path("/usr/share/fonts/truetype/lato")
    for kind, file in {"Text": text / "LiberationSerif-Regular.ttf", "TextBold": text / "LiberationSerif-Bold.ttf",
                       "TextItalic": text / "LiberationSerif-Italic.ttf", "TextBoldItalic": text / "LiberationSerif-BoldItalic.ttf",
                       "Code": text / "LiberationMono-Regular.ttf", "Sans": sans / "Lato-Regular.ttf",
                       "SansBold": sans / "Lato-Bold.ttf"}.items():
        pdfmetrics.registerFont(TTFont(kind, file))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextBold", italic="TextItalic", boldItalic="TextBoldItalic")
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansBold", italic="Sans", boldItalic="SansBold")


def formats():
    def make(name, font, size, leading, color=INK, **opts):
        return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading,
                              textColor=colors.HexColor(color), alignment=TA_LEFT, **opts)
    return {
        "kicker": make("kicker", "SansBold", 10, 12, TEAL, spaceAfter=13),
        "title": make("title", "SansBold", 30, 33, spaceAfter=13),
        "authors": make("authors", "Sans", 13, 17, GRAY, spaceAfter=15),
        "h2": make("section", "SansBold", 19, 22, spaceBefore=8, spaceAfter=12, keepWithNext=True),
        "h3": make("subsection", "SansBold", 11.6, 14.6, spaceBefore=10, spaceAfter=5, keepWithNext=True),
        "body": make("body", "Text", 11.5, 14.65, spaceAfter=9),
        "caption": make("caption", "Sans", 9.5, 12.4, GRAY, spaceBefore=5, spaceAfter=11),
        "ref": make("ref", "Text", 11.3, 14.1, spaceAfter=9, firstLineIndent=-18, leftIndent=18),
        "th": make("th", "SansBold", 9.6, 12),
        "td": make("td", "Sans", 9.6, 12),
    }


def markup(line):
    line = line.replace("&", "&amp;")
    line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
    line = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", rf'<link href="\2" color="{TEAL}">\1</link>', line)
    return line.replace("<code>", '<font name="Code" size="9.1">').replace("</code>", "</font>")


def signed(number, decimals=3):
    return f"{number:+.{decimals}f}".replace("-", "−")


def with_interval(summary):
    lower, upper = summary["ci95"]
    return f"{signed(summary['mean'])} pp [{signed(lower)}, {signed(upper)}]"


def significance(p):
    if p > .001:
        return f"{p:.3g}"
    a, b = f"{p:.2e}".split("e")
    return f"{a} × 10<sup>{str(int(b)).replace('-', '−')}</sup>"


def substitutions(data, draft):
    objective = data["objective"]
    visual = data["visual"]
    if not objective and not draft:
        raise ValueError("The matched objective results must be loaded before publication.")
    if not visual:
        raise ValueError("The blinded visual results must be loaded before rendering.")
    if objective:
        groups = [objective["families"][family] for family in ("mirrored", "triad")]
        fit = [group["sample_loss_odd_pp"] for group in groups]
        comp = [group["loss_difference_pp"] for group in groups]
        verdict = "made the contrast more positive" if all(c["mean"] > 0 and c["p_holm"] < .05 for c in comp) else "changed the contrast by a family-dependent amount"
        bad = sum(len(g["quality_failures"]) for g in groups)
        quality = "All 128 new sample-loss pair/recipe checks passed the validity diagnostic." if not bad else f"{128-bad} of 128 new sample-loss pair/recipe checks passed the validity diagnostic. The analysis retains all groups."
        fix = (
            "We then held the coupling architecture, exact starting weights, bank rows, minibatch order, learning rate, "
            "update count, and evaluation noise fixed. The alternative loss matched sorted minibatch projections over 64 "
            "unit directions per update, a sliced squared Wasserstein objective. Its contrasts were "
            f"{with_interval(fit[0])} for mirrored shapes and {with_interval(fit[1])} for the triad. Switching to the sample loss "
            f"{verdict}. The paired changes were {with_interval(comp[0])} and {with_interval(comp[1])}. "
            f"Holm-adjusted p = {significance(comp[0]['p_holm'])} and {significance(comp[1]['p_holm'])}, respectively. {quality}"
        )
        abstract = "Replacing likelihood with a sample-matching loss from identical coupling-flow weights attenuated the reversal." if all(f["mean"] > l for f,l in zip(fit,(-.300026,-.219631))) else "A matched loss intervention probed how much of the reversal follows from adaptation."
    else:
        fix = "The matched coupling-flow loss experiment is still processing."
        abstract = ""
    n = visual["n_per_arm"]
    x = visual["exact_counts"]
    a = visual["ambiguous_counts"]
    compare = visual["aligned_vs_shuffled"]
    lo, hi = compare["ci95_image_sampling"]
    by_group = ", ".join(f"{r['exact']['aligned']}/{r['n_per_arm']}" for r in visual["replicas"])
    illustration = visual["illustration"]
    cohorts = data["pixel"]["cohorts"]
    fresh = cohorts["fresh"]
    rows = ["| Decoder-sign × selection interaction | Initial 12 groups | Fresh 12 groups |"]
    for key, name in (("calibrated", "All draws at the calibrated direction"),
                      ("common_accepted", "Same recognized latents")):
        cells = [name]
        for cohort in ("initial", "fresh"):
            stats = cohorts[cohort][key]
            lower, upper = stats["ci95"]
            cells.append(f"{signed(stats['mean'], 2)} [{signed(lower, 2)}, {signed(upper, 2)}]")
        rows.append("| " + " | ".join(cells) + " |")
    return {
        "@@ABSTRACT_OBJECTIVE@@": abstract,
        "@@PAPER_OBJECTIVE@@": fix,
        "@@PIXEL_ABSTRACT@@": (
            "In a deliberately calibrated pixel flow, classifier-selected noise changed digit occupancy across two cohorts of 12 groups. "
            f"The fresh decoder-sign interaction was {signed(fresh['calibrated']['mean'], 2)} points and fell to "
            f"{fresh['orthogonal']['mean']:.3f} points when we rotated the allowed update by 90° at fixed data and loss."
        ),
        "@@PIXEL_TABLE@@": "\n".join(rows),
        "@@VISUAL_CAPTION@@": (
            f"Figure 6. Cat draws from three arms at the same initial latent "
            f"(group {illustration['replica'] + 1}, seed {illustration['seed']}). "
            "The aligned exact hit was selected for visibility. All counts use the full blinded bank."
        ),
        "@@VISUAL_RESULTS@@": (
            f"One blinded Codex rater scored every output. Exact detections were <b>{x['aligned']}/{n} aligned, "
            f"{x['shuffled']}/{n} shuffled, and {x['control']}/{n} ordinary</b>. The aligned runs gave {by_group}. "
            f"Ambiguous counts were {a['aligned']}, {a['shuffled']}, and {a['control']}, respectively. "
            f"The aligned-minus-shuffled gap was +{100*compare['difference']:.2f} pp "
            f"[{100*lo:.2f}, {100*hi:.2f}], a conservative 95% interval over paired image draws conditional on these models. "
            "The pattern supports a role for query–residual alignment in this fixed teacher pair."
        ),
    }


def table(rows, styles):
    contents = [[Paragraph(markup(val), styles["th" if i == 0 else "td"]) for val in row]
                for i, row in enumerate(rows)]
    layout = Table(contents, colWidths=(262, 110, 110), hAlign="CENTER")
    layout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcece8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f3f7f6"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, -1), (-1, -1), .6, colors.HexColor("#d2dfda")),
    ]))
    return layout


def story(styles, replacements):
    content = (HERE / "paper.md").read_text()
    for token, value in replacements.items():
        content = content.replace(token, value)
    if re.search(r"@@[A-Z_]+@@", content):
        raise ValueError("Paper has unresolved data markers.")
    result, rows = [], []
    for line in content.splitlines():
        if line.startswith("|"):
            rows.append([v.strip() for v in line.strip("|").split("|")])
            continue
        if rows:
            result.append(table(rows, styles))
            rows = []
        if not line:
            continue
        if line == "---PAGE---":
            result.append(PageBreak())
        elif line.startswith("!figure "):
            _, filename, width = line.split()
            w = float(width) * 72
            art = Image(str(ASSETS / filename))
            art.drawHeight, art.drawWidth = art.imageHeight / art.imageWidth * w, w
            result.extend([Spacer(1, 2), art])
        else:
            key, words = "body", line
            for prefix, name in (("### ", "h3"), ("## ", "h2"), ("# ", "title"), ("% ", "kicker"),
                                 ("@ ", "authors"), ("^ ", "caption"), (": ", "ref")):
                if line.startswith(prefix):
                    key, words = name, line[len(prefix):]
                    break
            result.append(Paragraph(markup(words), styles[key]))
    return result


def footer(canvas, doc):
    page = doc.page
    canvas.setStrokeColor(colors.HexColor("#dce5e2"))
    canvas.setLineWidth(.7)
    if page != 1:
        canvas.line(60, 744, 552, 744)
        canvas.setFillColor(colors.HexColor(GRAY))
        canvas.setFont("SansBold", 8.5)
        canvas.drawString(60, 752, "CARRIER ASYMMETRY AND GRADIENT ALIGNMENT")
    canvas.line(60, 43, 552, 43)
    canvas.setFillColor(colors.HexColor(GRAY))
    canvas.setFont("Sans", 8.7)
    canvas.drawString(60, 27, "Dayal & Ragunath   ·   Seminar final paper")
    canvas.drawRightString(552, 27, f"{page} / 10")


def main(output, draft):
    load_fonts()
    data = json.loads((ASSETS / "study-data.json").read_text())
    doc = SimpleDocTemplate(str(output), pagesize=letter, topMargin=54, bottomMargin=56, leftMargin=60, rightMargin=60,
                            title=TITLE,
                            author="Sarthak Dayal and Varun Ragunath",
                            subject="Seminar paper on subliminal learning in flow and diffusion models")
    doc.build(story(formats(), substitutions(data, draft)), onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--draft", action="store_true")
    args = cli.parse_args()
    main(args.output, args.draft)
