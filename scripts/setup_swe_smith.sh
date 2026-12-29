#!/usr/bin/env bash
# Fetch just RECAP's environment and dataset utilities, keeping its verl fork off sys.path.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
revision=$(python -c 'from self_summarization_agent.swe_smith import RECAP_REVISION; print(RECAP_REVISION)')
dest="$PWD/artifacts/recap"
if [[ ! -d "$dest/.git" ]]; then
    git clone --no-checkout --filter=blob:none https://github.com/eth-medical-ai-lab/recap.git "$dest"
    git -C "$dest" sparse-checkout set agent_system scripts/swe_agent/train
    git -C "$dest" checkout --detach "$revision"
fi
if [[ "$(git -C "$dest" rev-parse HEAD)" != "$revision" || -d "$dest/verl" ]]; then
    echo "Expected a sparse RECAP checkout at $revision in $dest" >&2
    exit 1
fi
export PYTHONPATH="$dest${PYTHONPATH:+:$PYTHONPATH}"
python "$dest/scripts/swe_agent/train/prepare_swe_training_data.py" --output-dir artifacts/swe_smith
