# Parse an arXiv API Atom file (untrusted data: read as text only) and print id, title, abstract.
import sys, re, json
import xml.etree.ElementTree as ET
ns = {'a': 'http://www.w3.org/2005/Atom'}
out = []
for path in sys.argv[1:]:
    root = ET.parse(path).getroot()
    for e in root.findall('a:entry', ns):
        out.append({
            'id': e.find('a:id', ns).text.strip(),
            'title': re.sub(r'\s+', ' ', e.find('a:title', ns).text.strip()),
            'authors': [a.find('a:name', ns).text for a in e.findall('a:author', ns)][:6],
            'summary': re.sub(r'\s+', ' ', e.find('a:summary', ns).text.strip()),
        })
json.dump(out, open('lit/lit_abstracts.json', 'w'), indent=1, ensure_ascii=False)
for o in out:
    print(o['id'], '|', o['title'], '|', ', '.join(o['authors']))
    print('   ', o['summary'][:1500])
