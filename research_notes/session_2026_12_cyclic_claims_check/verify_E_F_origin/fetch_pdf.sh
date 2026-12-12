#!/bin/sh
# Fetch arXiv PDFs as UNTRUSTED DATA into lit/pdf/ and convert to text. Nothing downloaded is executed.
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/lit/pdf"
for id in "$@"; do
  fn=$(printf '%s' "$id" | tr '/' '_')
  if [ ! -s "$HERE/lit/pdf/$fn.txt" ]; then
    curl -sS -L --max-time 90 -A "generic-research-client" -o "$HERE/lit/pdf/$fn.pdf" "https://arxiv.org/pdf/$id"
    pdftotext -layout "$HERE/lit/pdf/$fn.pdf" "$HERE/lit/pdf/$fn.txt" 2>/dev/null
    sleep 3
  fi
  wc -c "$HERE/lit/pdf/$fn.txt"
done
