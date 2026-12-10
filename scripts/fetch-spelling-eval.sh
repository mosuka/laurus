#!/usr/bin/env bash
# Fetch the two evaluation sets of misspellings into .cache/spelling-eval/
# for the spelling ranking evaluation (Issue #1944,
# laurus/examples/spelling_ranking_eval.rs).
#
# Sources:
#   - Wikipedia, "Lists of common misspellings/For machines":
#     https://en.wikipedia.org/wiki/Wikipedia:Lists_of_common_misspellings/For_machines
#     Lines `misspelling->correction[, correction...]` (4,310 of them in
#     revision 1199637275, 207 with more than one correction), misspellings
#     found in articles. License: CC BY-SA 4.0
#     (https://dumps.wikimedia.org/legal.html).
#     The script records the revision it fetched; set WIKI_REVISION to fetch
#     a given one again.
#   - Webis Query Spelling Corpus 2017 (Webis-QSpell-17), Hagen et al.,
#     SIGIR 2017: https://zenodo.org/records/3570912
#     54,772 search queries checked by hand, as `id;query;correction[;...]`
#     lines in corpus-webis-qspell-17.csv. License: CC BY 4.0.
#     zip of 2,285,705 bytes, checked against its SHA-256 below.
# Both are downloaded at run time and never committed.
#
# Usage:
#   ./scripts/fetch-spelling-eval.sh
#
# Skips each set that is already present.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="${REPO_ROOT}/.cache/spelling-eval"
mkdir -p "${CACHE_DIR}"

WIKI_TITLE="Wikipedia:Lists_of_common_misspellings/For_machines"
WIKI_FILE="${CACHE_DIR}/wikipedia-misspellings.txt"
WIKI_REVISION_FILE="${CACHE_DIR}/wikipedia-revision.txt"

WEBIS_URL="https://zenodo.org/records/3570912/files/corpus-webis-qspell-17.zip?download=1"
WEBIS_SHA256="f13bd165544ab2ac75d63de4334feb86d74d1b3dfbe48d79423133552b5054e4"
WEBIS_CSV="${CACHE_DIR}/corpus-webis-qspell-17.csv"

if [ -f "${WIKI_FILE}" ]; then
    echo "[fetch-spelling-eval] wikipedia-misspellings.txt: already present, skipping"
else
    revision="${WIKI_REVISION:-}"
    if [ -z "${revision}" ]; then
        revision="$(curl -fsSL --retry 3 --retry-delay 5 \
            "https://en.wikipedia.org/w/api.php?action=query&prop=revisions&rvprop=ids&format=json&titles=${WIKI_TITLE}" \
            | python3 -I -c 'import json, sys; page = next(iter(json.load(sys.stdin)["query"]["pages"].values())); print(page["revisions"][0]["revid"])')"
    fi
    echo "[fetch-spelling-eval] downloading the Wikipedia list, revision ${revision}"
    curl -fL --retry 3 --retry-delay 5 -o "${WIKI_FILE}.part" \
        "https://en.wikipedia.org/w/index.php?oldid=${revision}&action=raw"
    mv "${WIKI_FILE}.part" "${WIKI_FILE}"
    echo "${revision}" > "${WIKI_REVISION_FILE}"
fi
echo "[fetch-spelling-eval] wikipedia revision: $(cat "${WIKI_REVISION_FILE}")"
echo "[fetch-spelling-eval] wikipedia sha256: $(sha256sum "${WIKI_FILE}" | cut -d' ' -f1)"
echo "[fetch-spelling-eval] wikipedia lines with '->': $(grep -c -- '->' "${WIKI_FILE}" || true)"

if [ -f "${WEBIS_CSV}" ]; then
    echo "[fetch-spelling-eval] corpus-webis-qspell-17.csv: already present, skipping"
else
    ARCHIVE="${CACHE_DIR}/corpus-webis-qspell-17.zip"
    echo "[fetch-spelling-eval] downloading Webis-QSpell-17"
    curl -fL --retry 3 --retry-delay 5 -o "${ARCHIVE}.part" "${WEBIS_URL}"
    actual="$(sha256sum "${ARCHIVE}.part" | cut -d' ' -f1)"
    if [ "${actual}" != "${WEBIS_SHA256}" ]; then
        rm -f "${ARCHIVE}.part"
        echo "[fetch-spelling-eval] Webis-QSpell-17: sha256 ${actual}, expected ${WEBIS_SHA256}" >&2
        exit 1
    fi
    mv "${ARCHIVE}.part" "${ARCHIVE}"
    python3 -I -m zipfile -e "${ARCHIVE}" "${CACHE_DIR}"
    rm -f "${ARCHIVE}"
fi
echo "[fetch-spelling-eval] webis queries: $(wc -l < "${WEBIS_CSV}")"
