#!/bin/bash
# Pi speed of bake-off finalists with llama.cpp on the CPU (4 threads), run under the call guard.
#   pi_speed.sh REPO FILE REVISION SHA256 [...]     (groups of four, from the bake-off manifest)
# Each model is downloaded (rate-limited, guarded) to ~/models/llm/bakeoff/, checked against its
# sha256, then timed: prompt processing of a 32-token turn (pp32) and generation of 32 tokens
# (tg32), with an empty context and after 1024 tokens of conversation (-d 1024).
set -u
G=/var/tmp/llm/guard.sh
B=$HOME/opt/llama.cpp-v1.0.0/build/bin/llama-bench
D=$HOME/models/llm/bakeoff
mkdir -p "$D"
while [ $# -ge 4 ]; do
  repo=$1 file=$2 rev=$3 sum=$4; shift 4
  f="$D/$(basename "$file")"
  if [ ! -f "$f" ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$sum" ]; then
    $G curl -sSfL --limit-rate 6M -o "$f.part" "https://huggingface.co/$repo/resolve/$rev/$file" && mv "$f.part" "$f" || { echo "download failed: $file"; continue; }
    [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "sha256 mismatch: $file"; rm -f "$f"; continue; }
  fi
  echo "== $file"
  $G "$B" -m "$f" -t 4 -p 32 -n 32 -d 0,1024 -r 2 -o md 2>&1 | grep -E "^\|" | grep -v -- "---"
done
vcgencmd get_throttled
