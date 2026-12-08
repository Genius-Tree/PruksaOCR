#!/usr/bin/env bash
set -euo pipefail

# Deploy PruksaOCR full Python Gradio Space to https://huggingface.co/spaces/pramoths/PruksaOCR
# Prerequisite: `hf auth login` with a token that has WRITE access to the target namespace
# (Create/edit token at https://huggingface.co/settings/tokens)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ID="${1:-pramoths/PruksaOCR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "/Users/pramoth/work/project/akson-venv/bin/python" ]]; then
  PYTHON_BIN="/Users/pramoth/work/project/akson-venv/bin/python"
fi

"$PYTHON_BIN" - "$SCRIPT_DIR" "$REPO_ID" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi

space_dir = Path(sys.argv[1])
repo_id = sys.argv[2]
api = HfApi()

who = api.whoami()
print(f"Authenticated as: {who.get('name')} (orgs: {[o.get('name') for o in who.get('orgs', [])]})")

print(f"Ensuring Hugging Face Space exists: https://huggingface.co/spaces/{repo_id}")
api.create_repo(
    repo_id=repo_id,
    repo_type="space",
    space_sdk="gradio",
    exist_ok=True,
)

print(f"Uploading {space_dir} -> {repo_id} ...")
api.upload_folder(
    folder_path=str(space_dir),
    repo_id=repo_id,
    repo_type="space",
    ignore_patterns=["*.sh", ".env*", "__pycache__/**", ".DS_Store"],
    commit_message="Deploy PruksaOCR Python CPU ONNX Gradio Space",
)

print(f"\nDone! Live Space: https://huggingface.co/spaces/{repo_id}")
print(f"Embed URL: https://{repo_id.lower().replace('/', '-')}.hf.space")
PY
