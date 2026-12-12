"""Parse arXiv API XML (untrusted data) into a compact JSON of id/title/authors/abstract. Run with python3 -I."""
import sys, json, re
import xml.etree.ElementTree as ET
NS = {"a": "http://www.w3.org/2005/Atom"}
res = {}
for path in sys.argv[2:]:
    root = ET.parse(path).getroot()
    items = []
    for e in root.findall("a:entry", NS):
        items.append({
            "id": (e.findtext("a:id", "", NS) or "").replace("http://arxiv.org/abs/", ""),
            "title": re.sub(r"\s+", " ", e.findtext("a:title", "", NS) or "").strip(),
            "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)][:6],
            "published": (e.findtext("a:published", "", NS) or "")[:10],
            "abstract": re.sub(r"\s+", " ", e.findtext("a:summary", "", NS) or "").strip()})
    res[path.split("/")[-1]] = items
json.dump(res, open(sys.argv[1], "w"), indent=1)
for k, v in res.items():
    print("==", k, len(v))
    for it in v:
        print(" ", it["id"], "|", it["title"][:110], "|", ", ".join(it["authors"][:3]), "|", it["published"])
