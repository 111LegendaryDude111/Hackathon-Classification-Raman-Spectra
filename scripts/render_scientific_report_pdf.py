#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import wrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


PAGE_WIDTH = 8.27
PAGE_HEIGHT = 11.69

STYLES = {
    "title": {"fontsize": 16, "weight": "bold", "line_height": 0.029, "width": 86, "indent": 0.0},
    "section": {"fontsize": 11.5, "weight": "bold", "line_height": 0.021, "width": 100, "indent": 0.0},
    "body": {"fontsize": 9.4, "weight": "normal", "line_height": 0.0162, "width": 112, "indent": 0.0},
    "bullet": {"fontsize": 9.4, "weight": "normal", "line_height": 0.0162, "width": 104, "indent": 0.02},
    "code": {"fontsize": 8.7, "weight": "normal", "line_height": 0.015, "width": 106, "indent": 0.015},
}


def detect_style(line: str) -> tuple[str, str]:
    if line.startswith("# "):
        return "title", line[2:].strip()
    if line.startswith("## "):
        return "section", line[3:].strip()
    if line.startswith("- "):
        return "bullet", line[2:].strip()
    if line.startswith("`") and line.endswith("`") and len(line) > 2:
        return "code", line[1:-1]
    return "body", line


def iter_blocks(text: str) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    in_code_fence = False
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if not line.strip():
            blocks.append(("spacer", [""]))
            continue
        if in_code_fence:
            blocks.append(("code", [line]))
            continue
        style, content = detect_style(line)
        blocks.append((style, [content]))
    return blocks


def wrap_block(style: str, content_lines: list[str]) -> list[str]:
    if style == "spacer":
        return [""]
    style_cfg = STYLES[style]
    wrapped: list[str] = []
    for line in content_lines:
        if style == "bullet":
            bullet_lines = wrap(line, width=style_cfg["width"]) or [""]
            wrapped.append(f"- {bullet_lines[0]}")
            wrapped.extend(f"  {item}" for item in bullet_lines[1:])
        else:
            wrapped.extend(wrap(line, width=style_cfg["width"]) or [""])
    return wrapped


def render_pdf(source_path: Path, output_path: Path) -> None:
    blocks = iter_blocks(source_path.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    current_page: list[tuple[str, list[str]]] = []
    y_cursor = 0.965
    page_number = 0

    with PdfPages(output_path) as pdf:
        def flush_page() -> None:
            nonlocal current_page, page_number
            if not current_page:
                return
            page_number += 1
            fig = plt.figure(figsize=(PAGE_WIDTH, PAGE_HEIGHT))
            fig.patch.set_facecolor("white")
            y = 0.965
            for style, lines in current_page:
                if style == "spacer":
                    y -= 0.009
                    continue
                cfg = STYLES[style]
                x = 0.08 + cfg["indent"]
                for line in lines:
                    fig.text(
                        x,
                        y,
                        line,
                        ha="left",
                        va="top",
                        fontsize=cfg["fontsize"],
                        fontweight=cfg["weight"],
                        family="DejaVu Serif" if style != "code" else "DejaVu Sans Mono",
                    )
                    y -= cfg["line_height"]
                y -= 0.004
            fig.text(0.5, 0.025, str(page_number), ha="center", va="bottom", fontsize=9, family="DejaVu Serif")
            pdf.savefig(fig)
            plt.close(fig)
            current_page = []

        for style, content_lines in blocks:
            wrapped = wrap_block(style, content_lines)
            if style == "spacer":
                required = 0.009
            else:
                required = len(wrapped) * STYLES[style]["line_height"] + 0.004
            if y_cursor - required < 0.045:
                flush_page()
                y_cursor = 0.965
            current_page.append((style, wrapped))
            y_cursor -= required
        flush_page()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Render the scientific Markdown report to PDF.")
    parser.add_argument(
        "--source",
        default=str(root / "scientific_report_hsp70.md"),
        help="Path to the Markdown source report.",
    )
    parser.add_argument(
        "--output",
        default=str(root / "scientific_report_hsp70.pdf"),
        help="Path to the output PDF.",
    )
    args = parser.parse_args()
    render_pdf(Path(args.source), Path(args.output))


if __name__ == "__main__":
    main()
