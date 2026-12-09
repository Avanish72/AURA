"""Edit an AURA report: change the title/summary, add notes, hide sections, add your own sections.

All user text is HTML-escaped. `sanitize_html` strips scripts before any edited report is displayed.
"""
from __future__ import annotations

import html as _html
import re

NOTE_CSS = (".analyst-note{background:#fffbe6;border-left:4px solid #f0b400;padding:6px 12px;margin:10px 0}"
            ".custom-section{border-left:4px solid #0068c9;padding-left:12px}")


def text_to_html(text: str) -> str:
    """Plain text -> safe HTML: blank line = new paragraph, lines starting with '- ' = bullets, **bold** supported."""
    out = []
    for block in re.split(r"\n\s*\n", (text or "").strip()):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        esc = [re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _html.escape(ln.strip())) for ln in lines]
        if all(ln.lstrip().startswith(("- ", "* ")) for ln in lines):
            out.append("<ul>" + "".join(f"<li>{e[2:].strip()}</li>" for e in esc) + "</ul>")
        else:
            out.append("<p>" + "<br>".join(esc) + "</p>")
    return "".join(out)


def parse_report(report_html: str):
    """Split a report into (head, intro, sections[{'title','html'}])."""
    m = re.search(r"<body>(.*)</body>", report_html, re.S)
    if not m:
        return report_html, "", []
    head, body = report_html[:m.start(1)], m.group(1)
    parts = re.split(r"(?=<h2>)", body)
    sections = []
    for part in parts[1:]:
        m2 = re.match(r"<h2>(.*?)</h2>(.*)", part, re.S)
        if m2:
            sections.append({"title": _html.unescape(m2.group(1)), "html": m2.group(2)})
    return head, parts[0], sections


def plain_text(fragment: str) -> str:
    t = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", _html.unescape(t)).strip()


def apply_edits(report_html: str, edits: dict | None) -> str:
    """Return a new report with the edits applied. `edits` keys: title, author, summary, hidden (list of section
    titles), notes ({section title: text}), custom ([{'title','body'}]), footer."""
    edits = edits or {}
    head, intro, sections = parse_report(report_html)
    if not sections:
        return report_html
    head = head.replace("</style>", NOTE_CSS + "</style>", 1)
    if edits.get("title", "").strip():
        t = _html.escape(edits["title"].strip())
        intro = re.sub(r"<h1>.*?</h1>", f"<h1>{t}</h1>", intro, count=1, flags=re.S)
        head = re.sub(r"<title>.*?</title>", f"<title>{t}</title>", head, count=1, flags=re.S)
    if edits.get("author", "").strip():
        intro += f'<p class="note">Prepared by {_html.escape(edits["author"].strip())}</p>'
    hidden, notes = set(edits.get("hidden", [])), edits.get("notes", {})
    body = intro
    custom_html = "".join(
        f'<div class="custom-section"><h2>{_html.escape(c["title"].strip() or "Additional notes")}</h2>{text_to_html(c.get("body", ""))}</div>'
        for c in edits.get("custom", []) if c.get("title", "").strip() or c.get("body", "").strip())
    inserted = False
    for s in sections:
        if "Reproducibility" in s["title"] and custom_html and not inserted:
            body += custom_html
            inserted = True
        if s["title"] in hidden:
            continue
        content = s["html"]
        if "Executive summary" in s["title"] and edits.get("summary", "").strip():
            content = text_to_html(edits["summary"])
        note = notes.get(s["title"], "").strip()
        if note:
            content += f'<div class="analyst-note"><b>Analyst notes</b>{text_to_html(note)}</div>'
        body += f"<h2>{_html.escape(s['title'])}</h2>{content}"
    if custom_html and not inserted:
        body += custom_html
    if edits.get("footer", "").strip():
        body += f'<hr><div class="analyst-note">{text_to_html(edits["footer"])}</div>'
    return f"{head}{body}</body></html>"


def sanitize_html(page: str) -> str:
    """Remove scripts, embedded objects, inline event handlers and javascript: links before displaying edited HTML."""
    page = re.sub(r"<\s*(script|iframe|object|embed)\b.*?<\s*/\s*\1\s*>", "", page, flags=re.S | re.I)
    page = re.sub(r"<\s*(script|iframe|object|embed)\b[^>]*>", "", page, flags=re.I)
    page = re.sub(r"\son\w+\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", "", page, flags=re.I)
    page = re.sub(r"(href|src)\s*=\s*([\"']?)\s*javascript:[^\"'>\s]*\2", r"\1=\2#\2", page, flags=re.I)
    return page
