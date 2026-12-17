#!/usr/bin/env bash
# Fetch Japanese Wikipedia into .cache/japanese-reading-eval/ for the
# evaluation of reading candidates in spell correction (Issue #2019,
# laurus/examples/reading_correction_eval.rs), and check the typo pairs.
#
# Sources:
#   - Japanese Wikipedia, Hugging Face's wikimedia/wikipedia, config
#     20231101.ja: 15 Parquet files (3.9 GB), 1,389,467 articles. License:
#     CC BY-SA 4.0 and GFDL. Converted to one JSON line per article,
#     {"text": "<title>\n<text>"}, in jawiki.jsonl. The
#     conversion needs pyarrow: it runs under `uv` when uv is installed,
#     and otherwise with python3, which must import pyarrow.
#   - The Japanese Wikipedia Typo Dataset (JWTD), v1 and v2, Kyoto
#     University (Tanaka et al., ACL 2020 SRW,
#     https://aclanthology.org/2020.acl-srw.31; CC BY-SA 3.0 per its page).
#     Its archives are downloaded from its page by hand; pass the test
#     files as JWTD_V1 and JWTD_V2 (the `test.jsonl` of `jwtd.tar.gz` and
#     of `jwtd_v2.0.tar.gz`), and they are copied in.
# Nothing is committed.
#
# Usage:
#   JWTD_V1=/path/to/jwtd/test.jsonl JWTD_V2=/path/to/jwtd_v2.0/test.jsonl \
#     ./scripts/fetch-japanese-reading-eval.sh
#
# A Parquet file already fetched at the size the Hub lists is skipped, and
# so is the conversion when jawiki.jsonl is newer than every Parquet file.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="${REPO_ROOT}/.cache/japanese-reading-eval"
PARQUET_DIR="${CACHE_DIR}/jawiki-parquet"
JSONL="${CACHE_DIR}/jawiki.jsonl"
mkdir -p "${PARQUET_DIR}"

# 1. The Parquet files, at the sizes the Hub lists.
list=$(curl -sf "https://huggingface.co/api/datasets/wikimedia/wikipedia/tree/main/20231101.ja")
printf '%s' "${list}" | python3 -I -c '
import json, sys
for f in json.load(sys.stdin):
    print(f["path"], f["size"])
' > "${PARQUET_DIR}/files.txt"
echo "Parquet files listed: $(wc -l < "${PARQUET_DIR}/files.txt")"
while read -r path size; do
  dest="${PARQUET_DIR}/$(basename "${path}")"
  have=$(stat -L -c %s "${dest}" 2>/dev/null || echo 0)
  if [ "${have}" != "${size}" ]; then
    echo "Fetching ${path} (${size} bytes)"
    curl -sfL --retry 3 -o "${dest}" "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/${path}"
  fi
  have=$(stat -L -c %s "${dest}" 2>/dev/null || echo 0)
  if [ "${have}" != "${size}" ]; then
    echo "Size mismatch for ${dest}: ${have} bytes, the Hub lists ${size}" >&2
    exit 1
  fi
done < "${PARQUET_DIR}/files.txt"

# 2. One JSON line per article, in file order.
newest=$(ls -t "${PARQUET_DIR}"/*.parquet | head -1)
if [ ! -f "${JSONL}" ] || [ "${newest}" -nt "${JSONL}" ]; then
  converter=(python3 -I -c)
  if command -v uv > /dev/null; then
    converter=(uv run --no-project --with pyarrow python3 -I -c)
  fi
  "${converter[@]}" '
import json, sys
from pathlib import Path
import pyarrow.parquet as pq

parquet_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
count = 0
with open(str(out) + ".tmp", "w", encoding="utf-8") as f:
    for path in sorted(parquet_dir.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["title", "text"]):
            for title, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                f.write(json.dumps({"text": f"{title}\n{text}"}, ensure_ascii=False) + "\n")
                count += 1
Path(str(out) + ".tmp").rename(out)
print(f"Articles written: {count}")
' "${PARQUET_DIR}" "${JSONL}"
fi

# 3. The typo pairs, copied in when given.
for set in V1 V2; do
  var="JWTD_${set}"
  dest="${CACHE_DIR}/jwtd-$(echo "${set}" | tr 'A-Z' 'a-z')-test.jsonl"
  if [ -n "${!var:-}" ]; then
    cp "${!var}" "${dest}"
  fi
  if [ ! -f "${dest}" ]; then
    echo "Missing ${dest}: download JWTD ${set} from its page and pass its test.jsonl as ${var}" >&2
    exit 1
  fi
  echo "${dest}: $(wc -l < "${dest}") lines"
done
echo "Ready: ${CACHE_DIR}"
