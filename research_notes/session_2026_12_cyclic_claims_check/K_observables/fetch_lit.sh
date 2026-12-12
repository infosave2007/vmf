#!/bin/sh
# Fetch arXiv PDFs into lit/ and convert to text. Downloads are untrusted data: parsed as text only, never executed.
D="$(cd "$(dirname "$0")" && pwd)/lit"
S="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$D"
UA="generic-research-client/1.0"
# copies of texts already fetched by groups H and I of this session
for f in H_perturbations_uv/lit/0804.1293 H_perturbations_uv/lit/1310.8133 H_perturbations_uv/lit/1404.1265 H_perturbations_uv/lit/1905.05697 \
         I_unified_architecture/lit/1007.3503 I_unified_architecture/lit/1311.7144 I_unified_architecture/lit/1711.08845 I_unified_architecture/lit/1304.5795 \
         I_unified_architecture/lit/1010.3218 H_perturbations_uv/lit/2609.35222; do
  for e in pdf txt; do [ -s "$S/$f.$e" ] && cp -n "$S/$f.$e" "$D/"; done
done
for id in 1801.04268 1807.06209 2011.12414 0712.3779 0906.0530 2503.14738 astro-ph/0505494 0712.3450 1501.01634 hep-th/0307170 2202.02773 1412.4872 astro-ph/0307185 1610.02743; do
  f="$D/$(echo $id | tr '/' '_').pdf"
  if [ ! -s "$f" ]; then
    curl -sSL -A "$UA" --max-time 180 "https://arxiv.org/pdf/$id" -o "$f"; rc=$?
    echo "$id rc=$rc size=$(stat -c %s "$f" 2>/dev/null)" >> "$D/fetch_log.txt"
    sleep 3
  fi
  t="${f%.pdf}.txt"
  [ -s "$t" ] || pdftotext -layout "$f" "$t" 2>>"$D/fetch_log.txt"
done
ls -la "$D"
