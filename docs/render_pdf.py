"""Reusable Markdown-to-PDF renderer for MediAssist AI module explanations.

Converts a Markdown document into styled HTML using `markdown-it-py` and
`Pygments`, then renders it to a print-ready PDF via local headless Chrome
(falling back to Microsoft Edge), and verifies the generated PDF with PyMuPDF.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import pymupdf
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name, TextLexer

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
  }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 10.5pt;
    line-height: 1.55;
    color: #1f2937;
    max-width: 100%;
    margin: 0;
  }}
  h1 {{
    font-size: 20pt;
    color: #0f172a;
    border-bottom: 2.5px solid #2563eb;
    padding-bottom: 6px;
    margin-top: 0;
  }}
  h2 {{
    font-size: 14pt;
    color: #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin-top: 20px;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11.5pt;
    color: #0f172a;
    margin-top: 14px;
    break-after: avoid;
  }}
  p {{
    margin: 8px 0;
  }}
  ul, ol {{
    margin: 6px 0 10px 20px;
  }}
  li {{
    margin: 3px 0;
  }}
  code {{
    font-family: "Cascadia Code", Consolas, "Courier New", monospace;
    font-size: 9.2pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  pre, .codehilite pre {{
    font-family: "Cascadia Code", Consolas, "Courier New", monospace;
    font-size: 8.6pt;
    line-height: 1.42;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #2563eb;
    border-radius: 4px;
    padding: 10px 12px;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    padding: 0;
    font-size: inherit;
  }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin: 12px 0;
    font-size: 9.3pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e3a8a;
    color: #ffffff;
    text-align: left;
    padding: 7px 9px;
    border: 1px solid #1e3a8a;
  }}
  td {{
    padding: 6px 9px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  blockquote {{
    margin: 10px 0;
    padding: 8px 12px;
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    color: #1e293b;
    break-inside: avoid;
  }}
  hr {{
    border: 0;
    border-top: 1px solid #cbd5e1;
    margin: 16px 0;
  }}
  {pygments_css}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def _highlight_code(code: str, lang: str, _attrs: str) -> str:
    """Syntax-highlight fenced code blocks with Pygments."""
    try:
        lexer = get_lexer_by_name(lang) if lang else TextLexer()
    except Exception:
        lexer = TextLexer()
    formatter = HtmlFormatter(nowrap=False, cssclass="codehilite")
    return highlight(code, lexer, formatter)


def _find_browser() -> Path:
    for candidate in BROWSER_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Neither Chrome nor Edge was found at expected Windows paths: "
        + ", ".join(str(p) for p in BROWSER_CANDIDATES)
    )


def render_markdown_to_pdf(md_path: Path, pdf_path: Path) -> int:
    """Render a Markdown file to PDF and return the verified page count."""
    md_text = md_path.read_text(encoding="utf-8")
    md = (
        MarkdownIt("commonmark", {"html": False, "typographer": False, "highlight": _highlight_code})
        .enable("table")
        .enable("strikethrough")
    )
    body_html = md.render(md_text)
    pygments_css = HtmlFormatter(style="default").get_style_defs(".codehilite")
    title = md_path.stem.replace("_", " ")

    full_html = _HTML_TEMPLATE.format(
        title=title,
        pygments_css=pygments_css,
        body=body_html,
    )

    browser = _find_browser()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        html_path = Path(tmp_dir) / f"{md_path.stem}.html"
        html_path.write_text(full_html, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(
                f"Browser PDF export failed (code={result.returncode}): {result.stderr}"
            )

    with pymupdf.open(pdf_path) as doc:
        page_count = len(doc)
        if page_count <= 0:
            raise RuntimeError(f"Generated PDF has 0 pages: {pdf_path}")
    return page_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Markdown to PDF via headless Chrome/Edge.")
    parser.add_argument("markdown_path", type=Path, help="Input Markdown file.")
    parser.add_argument("pdf_path", type=Path, help="Output PDF file.")
    args = parser.parse_args()

    pages = render_markdown_to_pdf(args.markdown_path, args.pdf_path)
    print(f"Rendered {args.pdf_path} ({pages} pages)")


if __name__ == "__main__":
    main()
