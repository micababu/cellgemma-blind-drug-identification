#!/bin/zsh
set -euo pipefail
cd "${0:A:h:h}"
export PATH="$PWD/.venv/bin:$HOME/.lmstudio/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
exec >>logs/workflow.log 2>&1
print "Starting workflow at $(date -u)"
trap 'print "Workflow exit $? at $(date -u)"' EXIT
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.verify_sources
.venv/bin/python -m scripts.verify_reference
.venv/bin/python -m src.study resume
.venv/bin/python -m src.statistics_pipeline analyze
.venv/bin/python -m src.study verify
.venv/bin/python -m scripts.check_reconstruction
.venv/bin/python -m src.statistics_pipeline verify
print "Statistics verified at $(date -u)"
.venv/bin/python -m src.report
.venv/bin/python -m src.explorer all
.venv/bin/python -m src.visuals all
.venv/bin/python -m src.visuals verify
.venv/bin/python -m scripts.release_check
print "Workflow finished at $(date -u)"
