#!/usr/bin/env bash
# Continue the two December 26 runs on separate four-GPU groups.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="/root/.local/bin:$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
method=${1:-}
target=${2:-10}
if [[ ! $target =~ ^[1-9][0-9]{0,4}$ ]]; then
  echo 'Expected a final checkpoint number between 1 and 99999.' >&2
  exit 2
fi
case "$method" in
  grpo) run=grpo-rft3-20261226; devices=0,1,2,3; search=0,1; policy=2,3 ;;
  gae) run=hierarchical-gae-4value-rft3-20261226; devices=4,5,6,7; search=4,5; policy=6,7 ;;
  *) echo 'Usage: bash scripts/resume_rft3_rl.sh {grpo|gae} [final_checkpoint]' >&2; exit 2 ;;
esac
root="$PWD/artifacts/train/$run"
exec > >(tee -a "$root/training.log") 2>&1
exec 8>>"$PWD/artifacts/analysis/rl-rft3-20261226/lock"
flock -sn 8 || { echo 'The alternating scheduler is running.'; exit 1; }
exec 9>"$root/resume.lock"
flock -n 9 || { echo "$run is already running."; exit 1; }

checkpoint=$(cat "$root/latest")
if [[ $checkpoint != "$root"/checkpoints/iteration-* || ! ${checkpoint##*/} =~ ^iteration-([0-9]{5})$ || ! -f $checkpoint/.complete ]]; then
  echo "Check $root/latest and checkpoint completeness before resuming."
  exit 1
fi
current=$((10#${BASH_REMATCH[1]}))
if (( current < 1 || current > target )); then
  echo "Cannot resume from checkpoint $current to target $target."
  exit 1
fi
unset RAY_ADDRESS
export CUDA_VISIBLE_DEVICES="$devices" RAY_TMPDIR="/tmp/rft3-$method"
mkdir -p "$RAY_TMPDIR"
args=(--config "$root/config.yaml" --latest-root "$root" --resume --auto-value-pretraining
      --set "retrieval.gpu_ids=[$search]" --set "judge.gpu_ids=[$search]"
      --set "rollout.gpu_ids=[$policy]" --set "rollout.cache_gpu_ids=[$devices]"
      --set "training.gpu_ids=[$devices]" --set training.verl.address=local
      --set "training.verl.namespace=rft3-$method")
if [[ $method == gae ]]; then args+=(--set "training.value.gpu_ids=[$devices]"); fi
launch_iteration() {
  .venv/bin/python -m self_summarization_agent.iteration_launcher "${args[@]}" "$@"
}
echo "$(date -u) Resuming $run from $checkpoint through checkpoint $target on GPUs $devices"
for ((i=current+1; i<=target; i++)); do
  launch_iteration --iteration "$i"
  expected=$(printf '%s/checkpoints/iteration-%05d' "$root" "$i")
  [[ $(cat "$root/latest") == "$expected" && -f $expected/.complete ]] || exit 1
done
# Each update evaluates the preceding checkpoint. Evaluate the final one explicitly.
launch_iteration --iteration "$target" --eval-only
echo "$(date -u) $run finished checkpoint $target and its evaluation."
