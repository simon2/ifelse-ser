#!/bin/bash
# Download UniProtKB/Swiss-Prot (FASTA, about 90 MB) and the release note of the same directory
# into data/. Only downloads; run it on a machine with internet access, before run.sh.
#   ./fetch.sh
# The HTTP headers of the FASTA download are kept in data/headers.txt.
set -euo pipefail
cd "$(dirname "$0")"
base=https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete
mkdir -p data
curl -sS -fL --retry 3 -o data/reldate.txt "$base/reldate.txt"
curl -sS -fL --retry 3 -D data/headers.txt -o data/uniprot_sprot.fasta.gz "$base/uniprot_sprot.fasta.gz"
gzip -t data/uniprot_sprot.fasta.gz
cat data/reldate.txt
sha256sum data/uniprot_sprot.fasta.gz
