#!/usr/bin/env bash
# Run the open-weight model comparison through Hugging Face Inference Providers.
#
#   export HF_TOKEN=hf_...        token with "Make calls to Inference Providers"
#   ./scripts/run_models.sh pilot  300 clean cases per model: checks JSON output and cost
#   ./scripts/run_models.sh full   all 11,244 clean + 350 stress cases per model
#
# Replies are cached, so the full run reuses the pilot's 300 and an interrupted
# run picks up where it stopped. Check spend at huggingface.co/settings/billing.
set -euo pipefail
MODE=${1:-pilot}
WORKERS=${WORKERS:-8}
MODELS=(
  "openai/gpt-oss-120b"                      # strong open generalist, top-2 open model on Medmarks open-ended medical tasks
  "Qwen/Qwen3.8-27B"                         # newest generation, Apache-2.0, small enough to self-host
  "google/gemma-3-27b-it"                    # base of MedGemma; smallest non-English gap in HealMed
  "google/medgemma-27b-text-it:featherless-ai"  # Google's medical tune of Gemma 3 27B
)
for m in "${MODELS[@]}"; do
  echo "=== $m ($MODE)"
  if [ "$MODE" = pilot ]; then
    python -m agentval run --agent "hf:$m" --limit 300 --workers "$WORKERS" || echo "!! $m failed, continuing"
  else
    python -m agentval run --agent "hf:$m" --workers "$WORKERS" || echo "!! $m failed, continuing"
    python -m agentval run --agent "hf:$m" --set stress --workers "$WORKERS" || echo "!! $m stress failed, continuing"
  fi
done
python -m agentval compare
