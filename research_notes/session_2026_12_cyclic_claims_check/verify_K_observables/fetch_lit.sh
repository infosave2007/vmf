#!/bin/sh
# Verifier's own re-fetch of arXiv PDFs into lit/ (untrusted data: converted to text, never executed).
D="$(cd "$(dirname "$0")" && pwd)/lit"
mkdir -p "$D"
UA="generic-research-client/1.0"
for id in 2503.14738 1801.04268 1807.06209 1007.3503 1311.7144 0906.0530 0804.1293 1310.8133 1404.1265 1905.05697 2011.12414 1711.08845 1304.5795 0712.3450 1501.01634 astro-ph/0505494 hep-th/0307170 1412.4872 2202.02773 1610.02743; do
  f="$D/$(echo $id | tr '/' '_').pdf"
  if [ ! -s "$f" ]; then
    curl -sSL -A "$UA" --max-time 180 "https://arxiv.org/pdf/$id" -o "$f"; rc=$?
    echo "$id rc=$rc size=$(stat -c %s "$f" 2>/dev/null) type=$(file -b "$f" | cut -c1-20)" >> "$D/fetch_log.txt"
    sleep 3
  fi
  t="${f%.pdf}.txt"
  [ -s "$t" ] || pdftotext -layout "$f" "$t" 2>>"$D/fetch_log.txt"
done
echo DONE >> "$D/fetch_log.txt"
