#!/bin/sh
# Fetch arXiv abstracts (API) and a few PDFs into lit/ . Downloads are untrusted data: only parsed as text, never executed.
# usage: sh fetch_lit.sh
D="$(dirname "$0")/lit"
mkdir -p "$D"
UA="generic-research-client/1.0"
IDS="gr-qc/0204061,0909.3983,astro-ph/0310808,hep-th/0203101,0803.4212,0810.4886,1705.00192,1808.02032,gr-qc/9804051"
curl -sS -A "$UA" --max-time 60 "https://export.arxiv.org/api/query?id_list=$IDS&max_results=20" -o "$D/abs_ids.xml"
sleep 3
curl -sS -A "$UA" --max-time 60 "https://export.arxiv.org/api/query?search_query=all:friedmon+OR+all:friedmons&max_results=20" -o "$D/search_friedmon.xml"
sleep 3
curl -sS -A "$UA" --max-time 60 "https://export.arxiv.org/api/query?search_query=abs:%22semiclosed%22+OR+abs:%22semi-closed+world%22+OR+abs:%22bag+of+gold%22+OR+abs:%22bags+of+gold%22&max_results=30" -o "$D/search_semiclosed.xml"
sleep 3
for id in gr-qc/0204061 0909.3983 astro-ph/0310808 0803.4212; do
  f="$D/$(echo $id | tr '/' '_').pdf"
  [ -s "$f" ] || curl -sSL -A "$UA" --max-time 120 "https://arxiv.org/pdf/$id" -o "$f"
  sleep 3
done
ls -la "$D"
