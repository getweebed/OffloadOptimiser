#!/usr/bin/env bash
# Reproducible Phase 4 Linux PC benchmark runner for OffloadOptimiser.
# Reference hardware: AMD Ryzen 7 7800X3D (8C/16T), NVIDIA GeForce RTX 5070 12 GB, 32 GB RAM.
#
# Usage:
#   ./working/benchmarks/run-linux-rtx5070.sh           # Full suite (setup + download + optimize + analyze)
#   ./working/benchmarks/run-linux-rtx5070.sh --fresh   # Remove existing raw/*.jsonl before re-running
#   SKIP_DOWNLOAD=1 ./working/benchmarks/run-linux-rtx5070.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="working/benchmarks/.venv"
MODELS_DIR="working/benchmarks/models"
RAW_DIR="working/benchmarks/raw"
FRESH=0

for arg in "$@"; do
  case "${arg}" in
    --fresh) FRESH=1 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${MODELS_DIR}" "${RAW_DIR}"

# 1. Create isolated Python 3.12 virtualenv with CUDA 12.8 PyTorch + HuggingFace stack + OffloadOptimiser
if [[ ! -x "${VENV_DIR}/bin/offload-opt" ]]; then
  echo "[1/4] Setting up Python 3.12 virtual environment at ${VENV_DIR}..."
  uv venv --python 3.12 "${VENV_DIR}"
  uv pip install --python "${VENV_DIR}/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch
  uv pip install --python "${VENV_DIR}/bin/python" \
    transformers accelerate bitsandbytes huggingface_hub psutil airllm -e working/code
fi

PY="${VENV_DIR}/bin/python"
CLI="${VENV_DIR}/bin/offload-opt"

echo "[1/4] Verifying CUDA availability..."
"${PY}" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('CUDA OK:', torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

# 2. Capture live hardware profile
echo "[2/4] Capturing live hardware profile -> working/benchmarks/hardware-linux-rtx5070.json"
"${CLI}" profile --device-id linux-rtx5070 --json > working/benchmarks/hardware-linux-rtx5070.json

# 3. Download all 5 ungated Apache-2.0 models (pinned to exact verified commit SHAs)
if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
  echo "[3/4] Downloading ungated Apache-2.0 PC model suite (~64 GiB total)..."
  "${PY}" -u - <<'PYEOF'
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

models_dir = Path("working/benchmarks/models")
models_dir.mkdir(parents=True, exist_ok=True)

ggufs = [
    ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf"),
    ("Qwen/Qwen3-14B-GGUF", "530227a7d994db8eca5ab5ced2fb692b614357fd", "Qwen3-14B-Q4_K_M.gguf"),
    ("Qwen/Qwen3-30B-A3B-GGUF", "e4d4bafdfb96a411a163846265362aceb0b9c63a", "Qwen3-30B-A3B-Q4_K_M.gguf"),
    ("Qwen/Qwen3-32B-GGUF", "938a7432affaec9157f883a87164e2646ae17555", "Qwen3-32B-Q4_K_M.gguf"),
]
for repo_id, rev, fname in ggufs:
    target = models_dir / fname
    if target.exists() and target.stat().st_size > 0:
        print(f"[skip] {target} already present ({target.stat().st_size} bytes)")
        continue
    print(f"[download] {repo_id}@{rev[:8]}/{fname}")
    hf_hub_download(repo_id=repo_id, revision=rev, filename=fname, local_dir=str(models_dir))

hf_dir = models_dir / "Qwen3-8B-HF"
if (hf_dir / "config.json").exists() and any(hf_dir.glob("*.safetensors")):
    print(f"[skip] {hf_dir} already present")
else:
    print("[download] Qwen/Qwen3-8B@b968826d (BF16)")
    snapshot_download(
        repo_id="Qwen/Qwen3-8B",
        revision="b968826d9c46dd6066d109eabc6255188de91218",
        local_dir=str(hf_dir),
    )
PYEOF
fi

if [[ "${FRESH}" == "1" ]]; then
  rm -f \
    "${RAW_DIR}/linux-rtx5070-qwen3-8b-gguf.jsonl" \
    "${RAW_DIR}/linux-rtx5070-qwen3-8b-hf.jsonl" \
    "${RAW_DIR}/linux-rtx5070-qwen3-14b-gguf.jsonl" \
    "${RAW_DIR}/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl" \
    "${RAW_DIR}/linux-rtx5070-qwen3-32b-gguf.jsonl"
fi

# 4. Run 4-stage pruned offload optimization sequentially across all 5 models
echo "[4/4] Running OffloadOptimiser across all 5 models (sequential GPU execution)..."

echo "=== Model 1/5: Qwen3-8B (Q4_K_M GGUF, llama.cpp) ==="
"${CLI}" optimize \
  --model "${MODELS_DIR}/Qwen3-8B-Q4_K_M.gguf" \
  --repo-id Qwen/Qwen3-8B-GGUF \
  --backend llama.cpp \
  --device-id linux-rtx5070 \
  --sha256 \
  --ctx-size 4096 \
  --n-prompt 512 \
  --n-gen 128 \
  --warmup 1 \
  --repetitions 3 \
  --probe-timeout 120 \
  --timeout 300 \
  --output "${RAW_DIR}/linux-rtx5070-qwen3-8b-gguf.jsonl"

echo "=== Model 2/5: Qwen/Qwen3-8B (BF16 HF, pytorch_hf + --include-extreme) ==="
"${CLI}" optimize \
  --model "${MODELS_DIR}/Qwen3-8B-HF" \
  --repo-id Qwen/Qwen3-8B \
  --backend pytorch_hf \
  --device-id linux-rtx5070 \
  --ctx-size 4096 \
  --n-prompt 512 \
  --n-gen 128 \
  --warmup 1 \
  --repetitions 3 \
  --probe-timeout 180 \
  --timeout 300 \
  --include-extreme \
  --output "${RAW_DIR}/linux-rtx5070-qwen3-8b-hf.jsonl"

echo "=== Model 3/5: Qwen3-14B (Q4_K_M GGUF, llama.cpp) ==="
"${CLI}" optimize \
  --model "${MODELS_DIR}/Qwen3-14B-Q4_K_M.gguf" \
  --repo-id Qwen/Qwen3-14B-GGUF \
  --backend llama.cpp \
  --device-id linux-rtx5070 \
  --sha256 \
  --ctx-size 4096 \
  --n-prompt 512 \
  --n-gen 128 \
  --warmup 1 \
  --repetitions 3 \
  --probe-timeout 120 \
  --timeout 300 \
  --output "${RAW_DIR}/linux-rtx5070-qwen3-14b-gguf.jsonl"

echo "=== Model 4/5: Qwen3-30B-A3B MoE (Q4_K_M GGUF, llama.cpp) ==="
"${CLI}" optimize \
  --model "${MODELS_DIR}/Qwen3-30B-A3B-Q4_K_M.gguf" \
  --repo-id Qwen/Qwen3-30B-A3B-GGUF \
  --backend llama.cpp \
  --device-id linux-rtx5070 \
  --sha256 \
  --ctx-size 4096 \
  --n-prompt 512 \
  --n-gen 128 \
  --warmup 1 \
  --repetitions 3 \
  --probe-timeout 120 \
  --timeout 300 \
  --output "${RAW_DIR}/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl"

echo "=== Model 5/5: Qwen3-32B Dense (Q4_K_M GGUF, llama.cpp) ==="
"${CLI}" optimize \
  --model "${MODELS_DIR}/Qwen3-32B-Q4_K_M.gguf" \
  --repo-id Qwen/Qwen3-32B-GGUF \
  --backend llama.cpp \
  --device-id linux-rtx5070 \
  --sha256 \
  --ctx-size 4096 \
  --n-prompt 512 \
  --n-gen 128 \
  --warmup 1 \
  --repetitions 3 \
  --probe-timeout 180 \
  --timeout 360 \
  --output "${RAW_DIR}/linux-rtx5070-qwen3-32b-gguf.jsonl"

echo "=== Generating combined Pareto analysis ==="
"${CLI}" analyze \
  "${RAW_DIR}/linux-rtx5070-qwen3-8b-gguf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-8b-hf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-14b-gguf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-32b-gguf.jsonl" \
  --format markdown --all-runs \
  > working/benchmarks/summary-linux-rtx5070.md

"${CLI}" analyze \
  "${RAW_DIR}/linux-rtx5070-qwen3-8b-gguf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-8b-hf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-14b-gguf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl" \
  "${RAW_DIR}/linux-rtx5070-qwen3-32b-gguf.jsonl" \
  --format json \
  > working/benchmarks/summary-linux-rtx5070.json

echo "Done! Summary written to working/benchmarks/summary-linux-rtx5070.{md,json}"
