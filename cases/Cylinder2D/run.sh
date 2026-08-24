#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

rm -rf output

for gen in makeGeometry.py makeField.py; do
    [ -f "$gen" ] && python3 "$gen"
done

"$(git -C . rev-parse --show-toplevel)/bin/mrlbm" -dict case.dict
