#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m vm_adextract.app
