#!/usr/bin/env python3
"""arXiv API search; results are UNTRUSTED DATA stored under lit/ and parsed as text only."""
import sys, os, json, time, subprocess, urllib.parse
import xml.etree.ElementTree as ET
HERE = os.path.dirname(os.path.abspath(__file__))
NS = {'a': 'http://www.w3.org/2005/Atom'}
tag, query = sys.argv[1], sys.argv[2]
url = "https://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(query) + "&max_results=12&sortBy=submittedDate&sortOrder=descending"
fn = os.path.join(HERE, "lit", "search_%s.xml" % tag)
for attempt in range(4):
    subprocess.run(["curl", "-sS", "--max-time", "60", "-A", "generic-research-client", "-o", fn, url])
    try:
        root = ET.parse(fn).getroot(); break
    except Exception:
        time.sleep(6)
res = []
for e in root.findall('a:entry', NS):
    res.append(dict(id=e.find('a:id', NS).text.split('/abs/')[-1], title=" ".join(e.find('a:title', NS).text.split()),
                    published=e.find('a:published', NS).text[:10], abstract=" ".join(e.find('a:summary', NS).text.split())))
json.dump(res, open(os.path.join(HERE, "lit", "search_%s.json" % tag), "w"), ensure_ascii=False, indent=1)
for r in res:
    print(r['id'], r['published'], r['title'][:100]); print('   ', r['abstract'][:int(sys.argv[3]) if len(sys.argv) > 3 else 300])
