#!/usr/bin/env python3
"""Fetch arXiv abstracts through the export API. Downloads are UNTRUSTED DATA: stored under lit/ and parsed as text only."""
import sys, time, json, os, subprocess
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.join(HERE, "lit")
os.makedirs(LIT, exist_ok=True)
NS = {'a': 'http://www.w3.org/2005/Atom'}
tag = sys.argv[1]
ids = sys.argv[2:]
res = {}
for i in range(0, len(ids), 8):
    chunk = ids[i:i + 8]
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(chunk) + "&max_results=40"
    fn = os.path.join(LIT, "api_%s_%d.xml" % (tag, i))
    root = None
    for attempt in range(5):
        subprocess.run(["curl", "-sS", "--max-time", "60", "-A", "generic-research-client", "-o", fn, url])
        try:
            root = ET.parse(fn).getroot()
            break
        except Exception as exc:
            print("retry", attempt, exc, file=sys.stderr)
            time.sleep(5 + 5 * attempt)
    if root is None:
        continue
    for e in root.findall('a:entry', NS):
        if e.find('a:id', NS) is None or e.find('a:title', NS) is None:
            continue
        idv = e.find('a:id', NS).text.split('/abs/')[-1]
        res[idv] = dict(
            title=" ".join(e.find('a:title', NS).text.split()),
            authors=[a.find('a:name', NS).text for a in e.findall('a:author', NS)][:6],
            published=e.find('a:published', NS).text,
            abstract=" ".join(e.find('a:summary', NS).text.split()))
    time.sleep(3)
missing = [x for x in ids if not any(k.startswith(x) for k in res)]
json.dump(dict(found=res, requested=ids, missing=missing), open(os.path.join(LIT, "abs_%s.json" % tag), "w"), ensure_ascii=False, indent=1)
print("found", len(res), "missing", missing)
