"""Build the paper page: inline data/deck.json into paper.template.html.

Usage: .venv/bin/python build_paper.py
Writes paper/index.html, a single self-contained file.
"""
from pathlib import Path

HERE = Path(__file__).parent
page = (HERE / "paper.template.html").read_text().replace("__DATA__", (HERE / "data/deck.json").read_text().strip())
(HERE / "paper").mkdir(exist_ok=True)
(HERE / "paper/index.html").write_text(page)
print("wrote paper/index.html", len(page), "bytes")
