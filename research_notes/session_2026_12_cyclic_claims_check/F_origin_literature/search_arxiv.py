#!/usr/bin/env python3
"""Search arXiv via the export API (search_query). Results are untrusted text."""
import sys, time, json, os, re, subprocess, urllib.parse
import xml.etree.ElementTree as ET
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NS = {'a': 'http://www.w3.org/2005/Atom'}
allres = {}
for q in sys.argv[2:]:
    n = 8
    if '##' in q:
        q, n = q.split('##'); n = int(n)
    url = "https://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(q) + "&max_results=%d" % n
    fn = os.path.join(OUT, "s_%s.xml" % re.sub(r'[^0-9A-Za-z]', '_', q)[:60])
    out = []
    for attempt in range(5):
        r = subprocess.run(["curl", "-sS", "--max-time", "60", "-A", "generic-research-client", "-o", fn, url], capture_output=True, text=True)
        try:
            ET.parse(fn); break
        except Exception as e:
            print("retry", attempt, q, e, file=sys.stderr); time.sleep(6 + 6 * attempt)
    try:
        root = ET.parse(fn).getroot()
        for e in root.findall('a:entry', NS):
            idv = e.find('a:id', NS).text.split('/abs/')[-1]
            title = " ".join(e.find('a:title', NS).text.split())
            summ = " ".join(e.find('a:summary', NS).text.split())
            auth = [a.find('a:name', NS).text for a in e.findall('a:author', NS)]
            jr = e.find('{http://arxiv.org/schemas/atom}journal_ref')
            out.append(dict(id=idv, title=title, authors=auth[:5], published=e.find('a:published', NS).text[:10], journal_ref=(jr.text if jr is not None else None), abstract=summ))
    except Exception as ex:
        out = [dict(error=str(ex), stderr=r.stderr)]
    allres[q] = out
    time.sleep(3)
print(json.dumps(allres, ensure_ascii=False, indent=1))
