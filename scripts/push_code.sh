#!/bin/zsh
# Copy src/ and scripts/ into the landing Volume; notebooks import from there (workspace files give EIO on serverless).
set -e
V=${1:-/Volumes/workspace/dev_jordan_bee2012_hl/landing}
cd "$(dirname "$0")/.."
for d in src scripts; do
  databricks fs cp -r --overwrite "$d" "dbfs:$V/code/$d" >/dev/null
done
echo "code pushed to $V/code"
