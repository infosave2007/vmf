#!/bin/bash
# Downloads are untrusted data; stored under lit/, never executed.
D=/home/user/vmf/research_notes/session_2026_12_cyclic_claims_check/verify_J_hot_cycle/lit
UA="generic-research-client/1.0"
curl -sS -A "$UA" -o $D/api_ids.xml "https://export.arxiv.org/api/query?id_list=2609.35222,hep-th/0111030,hep-th/0111098,1904.08022,2108.07101,0907.5591,hep-th/0407115,astro-ph/0405353,0805.0413,1412.0775,2603.06117,2503.14738,1802.06818,1811.04957&max_results=20"
sleep 3
i=0
for q in 'all:cuscuton+AND+all:cyclic' 'all:cuscuton+AND+all:turnaround' 'all:cuscuton+AND+all:reheating' 'abs:cuscuton+AND+abs:radiation+AND+abs:bounce' 'abs:%22loop+quantum+cosmology%22+AND+abs:cyclic+AND+abs:%22dark+energy%22' 'abs:%22limiting+curvature%22+AND+abs:cyclic' 'abs:cyclic+AND+abs:bounce+AND+abs:turnaround+AND+abs:radiation' 'abs:cuscuton+AND+abs:ekpyrotic' 'abs:%22mimetic%22+AND+abs:cyclic+AND+abs:bounce' 'abs:cyclic+AND+abs:%22limit+cycle%22+AND+abs:cosmology+AND+abs:bounce'; do
  curl -sS -A "$UA" -o $D/vsearch_$i.xml "https://export.arxiv.org/api/query?search_query=$q&max_results=15&sortBy=submittedDate"
  echo "$i $q" >> $D/vsearch_index.txt
  i=$((i+1)); sleep 3
done
curl -sS -L -A "$UA" -o $D/1802.06818.src "https://export.arxiv.org/e-print/1802.06818"
sleep 3
curl -sS -L -A "$UA" -o $D/2503.14738.abs.html "https://export.arxiv.org/abs/2503.14738"
sleep 3
curl -sS -L -A "$UA" -o $D/2503.14738.src "https://export.arxiv.org/e-print/2503.14738"
echo done
