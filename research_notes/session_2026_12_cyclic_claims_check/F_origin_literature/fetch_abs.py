#!/usr/bin/env python3
"""Fetch arXiv abstracts via the export API. Downloads are untrusted data: only stored and parsed as text."""
import sys, time, json, os, re, subprocess
import xml.etree.ElementTree as ET

OUT = sys.argv[1]
ids = sys.argv[2:]
os.makedirs(OUT, exist_ok=True)
NS = {'a': 'http://www.w3.org/2005/Atom'}
res = {}
for i in range(0, len(ids), 10):
    chunk = ids[i:i+10]
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(chunk) + "&max_results=50"
    fn = os.path.join(OUT, "api_%s.xml" % re.sub(r'[^0-9A-Za-z]', '_', chunk[0]))
    root = None
    for attempt in range(5):
        r = subprocess.run(["curl", "-sS", "--max-time", "60", "-A", "generic-research-client", "-o", fn, url], capture_output=True, text=True)
        try:
            root = ET.parse(fn).getroot(); break
        except Exception as e:
            print("retry", attempt, chunk[0], e, file=sys.stderr); time.sleep(6 + 6 * attempt)
    if root is None:
        continue
    for e in root.findall('a:entry', NS):
        idv = e.find('a:id', NS).text.split('/abs/')[-1]
        title = " ".join(e.find('a:title', NS).text.split())
        summ = " ".join(e.find('a:summary', NS).text.split())
        auth = [a.find('a:name', NS).text for a in e.findall('a:author', NS)]
        pub = e.find('a:published', NS).text
        jr = e.find('{http://arxiv.org/schemas/atom}journal_ref')
        res[idv] = dict(title=title, authors=auth, published=pub, journal_ref=(jr.text if jr is not None else None), abstract=summ)
    time.sleep(3)
print(json.dumps(res, ensure_ascii=False, indent=1))
