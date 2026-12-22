"""One self-contained HTML page from the result page and the executed notebooks, for sharing.

Code cells are left out; text, tables and figures are kept. The page loads nothing from the network."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from pathlib import Path

from .registry import REPO

DOCS = REPO / "docs"
REPORT = DOCS / "report.html"
STYLE = """
:root { --ink: #1f1f1f; --muted: #5c5c5c; --line: #e3e3e3; --page: #ffffff; --link: #0072b2; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 16px/1.55 system-ui, "Segoe UI", Roboto, sans-serif; }
main { max-width: 60rem; margin: 0 auto; padding: 2rem 1.25rem 4rem; }
main > * { max-width: 44rem; } main > .wide, main > section { max-width: none; }
h1 { font-size: 1.9rem; line-height: 1.2; text-wrap: balance; } h2 { margin-top: 2.2rem; font-size: 1.3rem; }
a { color: var(--link); } img { max-width: 100%; height: auto; }
nav { border-block: 1px solid var(--line); padding: .8rem 0; margin: 1.5rem 0; font-size: .92rem; }
nav ol { margin: 0; padding-left: 1.4rem; columns: 2 16rem; }
.wide { overflow-x: auto; margin: 1rem 0; }
table { border: 0; border-collapse: collapse; font-size: .85rem; font-variant-numeric: tabular-nums; }
th, td { padding: .3rem .7rem; border: 0; border-bottom: 1px solid var(--line);
         white-space: nowrap; text-align: right; }
th { font-weight: 600; } tbody th, td:first-child, th:first-child { text-align: left; }
pre { white-space: pre-wrap; color: var(--muted); font-size: .82rem; }
code { font-size: .9em; } section { border-top: 1px solid var(--line); margin-top: 3rem; }
section > * { max-width: 44rem; } section > .wide { max-width: none; }
@media (max-width: 40rem) { th, td { padding: .3rem .4rem; }
  tbody th, td:first-child, th:first-child { white-space: normal; min-width: 7.5rem; }
  td { white-space: normal; } }
"""


def _markdown(text: str) -> str:
    import mistune  # installed with nbconvert

    return mistune.create_markdown(plugins=["table"])(text)


def _embed(page: str, base: Path) -> str:
    """Put local images into the page; links to other files of the repository keep only their text."""
    def image(m: re.Match) -> str:
        data = base64.b64encode((base / m[1]).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    page = re.sub(r'src="(?!data:|https?:)([^"]+\.png)"', image, page)
    return re.sub(r'<a href="(?!https?:|#)[^"]*">(.*?)</a>', r"\1", page)


def _output(out: dict, alt: str = "Figure") -> str:
    data = out.get("data", {})
    if "image/png" in data:
        source = f"data:image/png;base64,{data['image/png'].strip()}"
        return f'<div class="wide"><img alt="{alt}" src="{source}"></div>'
    if "text/html" in data:
        table = re.sub(r"<style.*?</style>", "", "".join(data["text/html"]), flags=re.S)
        return f'<div class="wide">{table}</div>'
    text = "".join(out.get("text", data.get("text/plain", "")))
    return f"<pre>{html.escape(text)}</pre>" if text else ""


def _section(path: Path) -> tuple[str, str]:
    """(title, body) of one executed notebook."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    parts = []
    for cell in cells:
        if cell["cell_type"] == "markdown":
            parts.append(_markdown("".join(cell["source"])))
        else:
            saved = re.search(r'viz\.save\(fig, "\d+_(\w+)"', "".join(cell["source"]))
            alt = f"Figure: {saved[1].replace('_', ' ')}" if saved else "Figure"
            parts += [_output(o, alt) for o in cell.get("outputs", [])]
    body = "\n".join(parts)
    title = re.search(r"<h1>(.*?)</h1>", body, flags=re.S)
    return (title[1] if title else path.stem), body.replace("<h1>", "<h2>", 1).replace("</h1>", "</h2>", 1)


def source_hash(result: Path = DOCS / "RESULT.md", notebooks: Path = REPO / "notebooks") -> str:
    """Changes when the result page or any notebook changes, so a test can tell that the page is stale."""
    texts = [p.read_text(encoding="utf-8") for p in (result, *sorted(notebooks.glob("*.ipynb")))]
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


def build(result: Path = DOCS / "RESULT.md", notebooks: Path = REPO / "notebooks") -> str:
    front = _embed(_markdown(result.read_text(encoding="utf-8")), result.parent)
    front = front.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
    front = re.sub(r"<p>(<img.*?>)</p>", r'<div class="wide">\1</div>', front, flags=re.S)
    sections = [_section(p) for p in sorted(notebooks.glob("*.ipynb"))]
    # Notebook titles already carry their number.
    contents = "".join(f'<li><a href="#s{i}">{re.sub(r"^[0-9]+[.] ", "", t)}</a></li>'
                       for i, (t, _) in enumerate(sections, 1))
    body = "\n".join(f'<section id="s{i}">{b}</section>' for i, (_, b) in enumerate(sections, 1))
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta name="source-hash" content="{source_hash(result, notebooks)}">'
            f"<title>What survives an honest test</title><style>{STYLE}</style></head>\n"
            f"<body><main>\n{front}\n<nav><strong>The notebooks behind it</strong><ol>{contents}</ol></nav>\n"
            f"{body}\n</main></body></html>\n")


def write(out: Path = REPORT) -> Path:
    out.write_text(build(), encoding="utf-8", newline="\n")
    return out
