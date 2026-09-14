#!/bin/bash
# Extract each zip into ./extracted/<archive_name>/ ; skip if already done.
# Originals are never modified or deleted (read-only ops only).
set -u
cd /Users/stephanienoe/Desktop/shrak
mkdir -p extracted
total=$(ls -1 *.zip | wc -l | tr -d ' ')
i=0
for z in *.zip; do
  i=$((i+1))
  name="${z%.zip}"
  dest="extracted/$name"
  marker="$dest/.extract_complete"
  if [ -f "$marker" ]; then
    echo "[$i/$total] SKIP (already extracted): $name"
    continue
  fi
  echo "[$i/$total] EXTRACTING: $name ($(du -h "$z" | cut -f1))"
  mkdir -p "$dest"
  if unzip -q -o "$z" -d "$dest"; then
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$marker"
    echo "[$i/$total] DONE: $name -> $(find "$dest" -type f ! -name '.extract_complete' | wc -l | tr -d ' ') files"
  else
    echo "[$i/$total] FAILED: $name (exit $?)" >&2
  fi
done
echo "ALL ARCHIVES PROCESSED"
