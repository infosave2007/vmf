#!/usr/bin/env python3
"""P7: a few arXiv API searches (titles/abstracts only). Results are untrusted data stored under lit/; only parsed as text."""
import json, re, subprocess, time, urllib.parse, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
QUERIES = [
 'all:cuscuton AND all:cyclic',
 'all:cuscuton AND all:turnaround',
 'all:cuscuton AND all:bounce',
 'abs:"loop quantum cosmology" AND abs:cyclic AND abs:ekpyrotic',
 'abs:"loop quantum cosmology" AND abs:cyclic AND abs:"dark energy"',
 'abs:"limiting curvature" AND abs:cyclic',
 'abs:cyclic AND abs:bounce AND abs:kination AND abs:reheating',
 'abs:cyclic AND abs:"modified Friedmann" AND abs:radiation AND abs:turnaround',
 'abs:"cyclic universe" AND abs:"entropy" AND abs:"loop quantum"',
 'abs:"cyclic" AND abs:"mimetic" AND abs:bounce',
 'abs:"braneworld" AND abs:"cyclic" AND abs:"phantom" AND abs:bounce',
 'abs:"hysteresis" AND abs:"cyclic universe"',
]
out = {}
for i, q in enumerate(QUERIES):
    url = 'https://export.arxiv.org/api/query?search_query=' + urllib.parse.quote(q) + '&start=0&max_results=25&sortBy=relevance'
    fn = os.path.join(HERE, 'lit', 'search_%02d.xml' % i)
    subprocess.run(['curl', '-s', '--max-time', '60', url, '-o', fn])
    s = open(fn, encoding='utf-8', errors='replace').read()
    tot = re.search(r'<opensearch:totalResults[^>]*>(\d+)<', s)
    rows = []
    for e in s.split('<entry>')[1:]:
        g = lambda t: (re.search(r'<%s>(.*?)</%s>' % (t, t), e, re.S) or [None, ''])[1]
        rows.append({'id': g('id').strip().replace('http://arxiv.org/abs/', ''), 'date': g('published')[:10], 'title': ' '.join(g('title').split()),
                     'first_author': (re.findall(r'<name>(.*?)</name>', e) or [''])[0], 'abstract_head': ' '.join(g('summary').split())[:400]})
    out[q] = {'total': int(tot.group(1)) if tot else None, 'rows': rows}
    print(q, '->', out[q]['total']); sys.stdout.flush()
    time.sleep(3.2)
json.dump(out, open(os.path.join(HERE, 'p7_search.json'), 'w'), indent=1)
