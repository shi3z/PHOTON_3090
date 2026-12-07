#!/bin/bash
# usage: run.sh <worker|""> <input.jsonl>
W=${1:-$HOME/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/.build/photon-core}
"$W" serve-internal 40000 8 cuda < "$2" 2>/dev/null | python3 "$(dirname "$0")/stats.py"
