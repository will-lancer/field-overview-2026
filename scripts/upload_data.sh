#!/usr/bin/env bash
# Publish data/ as the Hugging Face dataset wlancer/ai-safety-research-2026 (for the maintainer; needs `hf auth login`).
# data/ and the dataset have the same layout, and data/README.md is the dataset card. local/ is never uploaded.
# Usage: bash scripts/upload_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=wlancer/ai-safety-research-2026
uvx --from huggingface_hub hf upload "$REPO" data . --repo-type dataset --exclude ".cache/*" --exclude "*.DS_Store" \
  --commit-message "Update data"
uvx --from huggingface_hub hf upload "$REPO" LICENSE-DATA.md LICENSE-DATA.md --repo-type dataset \
  --commit-message "Update data license"
