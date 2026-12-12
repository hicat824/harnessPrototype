"""Regenerate the single offline HTML from the editable source files."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def read(name):
    return (SRC / name).read_text(encoding="utf-8")


def build():
    styles = "\n".join(read(name) for name in ("ui.css", "window-layouts.css", "workareas.css"))
    scripts = "\n".join(read(name) for name in ("data.js", "conversations.js", "scene.js", "windows.js", "thumbnails.js", "conversation-views.js", "app.js"))
    scripts = scripts.replace('/*__OFFICE_SVG__*/""', json.dumps(read("office.svg"), ensure_ascii=False))
    result = read("shell.html").replace("%%STYLE%%", styles).replace("%%SCRIPT%%", scripts)
    (ROOT / "index.html").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    build()
