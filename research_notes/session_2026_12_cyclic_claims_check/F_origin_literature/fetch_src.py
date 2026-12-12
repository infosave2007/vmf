#!/usr/bin/env python3
"""Download arXiv e-print sources into lit/src/<id>/ and unpack them as plain data (never executed)."""
import sys, os, re, subprocess, time, tarfile, gzip, io
OUT = sys.argv[1]
for aid in sys.argv[2:]:
    d = os.path.join(OUT, re.sub(r'[^0-9A-Za-z.]', '_', aid))
    os.makedirs(d, exist_ok=True)
    raw = os.path.join(d, "eprint.bin")
    if not os.path.exists(raw) or os.path.getsize(raw) < 200:
        for attempt in range(4):
            r = subprocess.run(["curl", "-sSL", "--max-time", "120", "-A", "generic-research-client", "-o", raw, "https://export.arxiv.org/e-print/" + aid], capture_output=True, text=True)
            if os.path.exists(raw) and os.path.getsize(raw) > 200: break
            time.sleep(8 + 6 * attempt)
        time.sleep(4)
    data = open(raw, 'rb').read()
    kind = "unknown"
    try:
        if data[:2] == b'\x1f\x8b':
            inner = gzip.decompress(data)
            try:
                tf = tarfile.open(fileobj=io.BytesIO(inner))
                tf.extractall(os.path.join(d, "x"), filter='data'); kind = "tar.gz"
            except tarfile.ReadError:
                os.makedirs(os.path.join(d, "x"), exist_ok=True)
                open(os.path.join(d, "x", "main.tex"), 'wb').write(inner); kind = "gz single"
        elif data[:4] == b'%PDF':
            open(os.path.join(d, "paper.pdf"), 'wb').write(data); kind = "pdf"
        else:
            try:
                tf = tarfile.open(fileobj=io.BytesIO(data)); tf.extractall(os.path.join(d, "x"), filter='data'); kind = "tar"
            except Exception:
                os.makedirs(os.path.join(d, "x"), exist_ok=True)
                open(os.path.join(d, "x", "main.tex"), 'wb').write(data); kind = "plain"
    except Exception as e:
        kind = "error %s" % e
    print(aid, len(data), kind)
