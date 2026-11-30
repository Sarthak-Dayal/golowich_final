"""Render the illustrated confirmation report as a self-contained PDF."""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from PIL import Image


WIDTH, HEIGHT, MARGIN = 8.5, 11, .70
BODY = WIDTH - 2 * MARGIN
BOTTOM = .73
INK, MUTED, ACCENT = "#172b3c", "#445b6b", "#155d91"
matplotlib.rcParams["pdf.fonttype"] = 42


def plain(text):
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("**", "").replace("`", "")


class Report:
    def __init__(self, pdf, source, running_title, footer, compact=False):
        self.pdf, self.source = pdf, source
        self.running_title, self.footer = running_title, footer
        self.compact = compact
        self.figure = None
        self.number = 0

    def page(self):
        if self.figure is not None:
            self.pdf.savefig(self.figure)
            plt.close(self.figure)
        self.figure = plt.figure(figsize=(WIDTH, HEIGHT), dpi=100, facecolor="white")
        self.number += 1
        self.y = 10.06
        self.text(MARGIN, 10.58, self.running_title, 8.2, weight="bold", color=ACCENT)
        self.figure.add_artist(Rectangle((MARGIN / WIDTH, .59 / HEIGHT), BODY / WIDTH, .008,
                                         transform=self.figure.transFigure, facecolor="#dce4eb", linewidth=0))
        self.text(MARGIN, .45, self.footer, 8, color=MUTED)
        self.text(WIDTH - MARGIN, .45, str(self.number), 8, color=MUTED, ha="right")

    def text(self, x, y, value, size, weight="normal", color=INK, **kwargs):
        self.figure.text(x / WIDTH, y / HEIGHT, value, size=size, weight=weight, color=color,
                         family="DejaVu Sans", va="top", **kwargs)

    def wrap(self, text, width, size, weight):
        renderer = self.figure.canvas.get_renderer()
        properties = FontProperties(family="DejaVu Sans", size=size, weight=weight)
        lines = []
        line = ""
        for word in text.split():
            candidate = f"{line} {word}".strip()
            length = renderer.get_text_width_height_descent(candidate, properties, ismath=False)[0] / self.figure.dpi
            if length > width and line:
                lines.append(line)
                line = word
            else:
                line = candidate
        return [*lines, line] if line else lines

    def paragraph(self, source, size=10.5, weight="normal", color=INK, before=0., after=None):
        if after is None:
            after = .095 if self.compact else .13
        lines = self.wrap(plain(source), BODY, size, weight)
        leading = (1.27 if self.compact else 1.34) * size / 72
        wanted = before + len(lines) * leading + after
        if self.y - wanted < BOTTOM:
            self.page()
        self.y -= before
        for line in lines:
            self.text(MARGIN, self.y, line, size, weight, color)
            self.y -= leading
        self.y -= after

    def image(self, image_path):
        path = self.source.parent / image_path
        with Image.open(path) as image:
            ratio = image.width / image.height
            height_limit = 3.8 if image_path.startswith("blind_audit/") else 5.65
            if self.compact:
                photographic = {"sit_paired_samples.png", "sit_replicated_pairs.png"}
                height_limit = 3.6 if path.name in photographic else 2.5
            gallery = {"mnist_digit_frequencies.png", "mnist_generated_digits.png", "mnist_class_switches.png"}
            width = min(BODY * .88 if path.name in gallery else BODY, height_limit * ratio)
            height = width / ratio
            if self.y - height - .12 < BOTTOM:
                self.page()
            position = ((WIDTH - width) / (2 * WIDTH), (self.y - height) / HEIGHT, width / WIDTH, height / HEIGHT)
            ax = self.figure.add_axes(position)
            ax.imshow(image)
            ax.axis("off")
        self.y -= height + .15

    def table(self, lines):
        rows = [[plain(item.strip()) for item in line.strip().strip("|").split("|")] for line in lines if not re.fullmatch(r"[|:\- ]+", line)]
        lengths = [max(len(cell) for cell in column) for column in zip(*rows, strict=True)]
        weights = [max(2.8, length**.65) for length in lengths]
        widths = [BODY * ratio / sum(weights) for ratio in weights]
        cells = [[self.wrap(cell, width - .18, 8.5, "bold" if row == 0 else "normal")
                  for cell, width in zip(items, widths, strict=True)] for row, items in enumerate(rows)]
        heights = [max(map(len, row)) * .145 + .14 for row in cells]
        if self.y - sum(heights) - .15 < BOTTOM:
            self.page()
        for row, (items, height) in enumerate(zip(cells, heights, strict=True)):
            face = "#e5eef6" if row == 0 else "#f4f7fa" if row % 2 else "white"
            self.figure.add_artist(Rectangle((MARGIN / WIDTH, (self.y - height) / HEIGHT), BODY / WIDTH,
                                             height / HEIGHT, transform=self.figure.transFigure, facecolor=face, linewidth=0))
            x = MARGIN
            for column, width in zip(items, widths, strict=True):
                for j, line in enumerate(column):
                    self.text(x + .085, self.y - .082 - .145 * j, line, 8.5, "bold" if row == 0 else "normal")
                x += width
            self.y -= height
        self.y -= .17

    def render(self):
        self.page()
        current = self.source.read_text().strip()
        for block in re.split(r"\n\s*\n", current):
            if block.startswith("# "):
                self.paragraph(block[2:], size=25, weight="bold", after=.16)
            elif block.startswith("## "):
                self.page()
                self.paragraph(block[3:], size=22 if self.compact else 24, weight="bold", after=.19)
            elif block.startswith("### "):
                self.paragraph(block[4:], size=13, weight="bold", color=ACCENT, before=.08, after=.08)
            elif block.startswith("|"):
                self.table(block.splitlines())
            elif match := re.fullmatch(r"!\[[^]]*\]\(([^)]+)\)", block):
                self.image(match[1])
            elif block.startswith("*Figure "):
                self.paragraph(block.strip("*"), size=9, color=MUTED, after=.15)
            elif block.startswith("- "):
                for line in block.splitlines():
                    self.paragraph("• " + line[2:], after=.065)
                self.y -= .075
            else:
                self.paragraph(block)
        self.pdf.savefig(self.figure)
        plt.close(self.figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Preference transfer in flow models")
    parser.add_argument("--running-title", default="FLOW-MODEL PREFERENCE TRANSFER")
    parser.add_argument("--footer", default="Confirmation study  ·  MNIST and finished numerical sequences")
    parser.add_argument("--compact", action="store_true", help="Use closer spacing and shorter figures for a denser report")
    args = parser.parse_args()
    meta = {"Title": args.title}
    with PdfPages(args.out, metadata=meta) as pdf:
        Report(pdf, args.source, args.running_title, args.footer, args.compact).render()
