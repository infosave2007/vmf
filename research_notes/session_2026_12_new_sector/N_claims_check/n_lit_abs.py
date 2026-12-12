#!/usr/bin/env python3
"""Extract title/authors/abstract from downloaded arXiv abs pages (untrusted data: parsed as text only).
Usage: python -I n_lit_abs.py lit/ID/abs.html ..."""
import html, re, sys
for p in sys.argv[1:]:
    t = open(p, encoding="utf-8", errors="replace").read()
    title = re.search(r'<meta name="citation_title" content="([^"]*)"', t)
    authors = re.findall(r'<meta name="citation_author" content="([^"]*)"', t)
    date = re.search(r'<meta name="citation_date" content="([^"]*)"', t)
    ab = re.search(r'<meta name="citation_abstract" content="(.*?)"\s*/?>', t, flags=re.S)
    print("==", p)
    print("TITLE:", html.unescape(title.group(1)) if title else None)
    print("AUTHORS:", "; ".join(html.unescape(a) for a in authors))
    print("DATE:", date.group(1) if date else None)
    print("ABSTRACT:", re.sub(r"\s+", " ", html.unescape(ab.group(1))) if ab else None)
