#!/usr/bin/env bash
# Reproducible Phase 4b MacBook Air M2 (8 GB Unified RAM) benchmark runner for OffloadOptimiser.
# Reference hardware: MacBook Air, Apple M2, 8 GB Unified RAM, macOS 27.3 (Golden Gate).
#
# Usage:
#   ./working/benchmarks/run-macbook-m2-8gb.sh                          # Full 4-model suite
#   ./working/benchmarks/run-macbook-m2-8gb.sh --dry-run                # Preview plan without downloading or running inference
#   ./working/benchmarks/run-macbook-m2-8gb.sh --models qwen3-1.7b,qwen3-4b
#   ./working/benchmarks/run-macbook-m2-8gb.sh --fresh                  # Remove existing macbook raw/*.jsonl before re-running
#   ./working/benchmarks/run-macbook-m2-8gb.sh --cooldown 30            # Custom thermal cooldown (seconds) between models
#   ./working/benchmarks/run-macbook-m2-8gb.sh --skip-download          # Reuse already-downloaded GGUF files
#
# Valid model keys for --models (comma-separated, or 'all'):
#   qwen3-1.7b, qwen3-4b, qwen3-8b, olmoe-1b-7b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Ensure Homebrew paths on Apple Silicon / Intel macOS are visible in non-login shells
for brew_bin in /opt/homebrew/bin /usr/local/bin; do
  if [[ -d "${brew_bin}" && ":${PATH}:" != *":${brew_bin}:"* ]]; then
    export PATH="${brew_bin}:${PATH}"
  fi
done

VENV_DIR="working/benchmarks/.venv"
MODELS_DIR="working/benchmarks/models"
RAW_DIR="working/benchmarks/raw"
MANIFEST_PATH="working/benchmarks/models-manifest-macbook.json"
HW_JSON_PATH="working/benchmarks/hardware-macbook-m2-8gb.json"
HW_SYS_PATH="working/benchmarks/hardware-macbook-m2-8gb-system.txt"
SESSION_LOG="${RAW_DIR}/macbook-m2-8gb-session.log"
DEVICE_ID="macbook-m2-8gb"

ALL_MODELS=("qwen3-1.7b" "qwen3-4b" "qwen3-8b" "olmoe-1b-7b")
SELECTED_MODELS=("${ALL_MODELS[@]}")

FRESH=0
DRY_RUN=0
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
COOLDOWN_S=25

usage() {
  sed -n '2,15p' "$0" | sed -E 's/^# ?//'
}

is_valid_model() {
  local needle="$1"
  local m
  for m in "${ALL_MODELS[@]}"; do
    if [[ "${m}" == "${needle}" ]]; then
      return 0
    fi
  done
  return 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --fresh)
      FRESH=1
      shift
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    --cooldown)
      if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ ]]; then
        echo "Error: --cooldown requires a non-negative integer (seconds)." >&2
        exit 2
      fi
      COOLDOWN_S="$2"
      shift 2
      ;;
    --models)
      if [[ $# -lt 2 ]]; then
        echo "Error: --models requires a comma-separated list (e.g. qwen3-1.7b,qwen3-4b) or 'all'." >&2
        exit 2
      fi
      if [[ "$2" == "all" ]]; then
        SELECTED_MODELS=("${ALL_MODELS[@]}")
      else
        if [[ -z "$2" ]]; then
          echo "Error: --models list was empty." >&2
          exit 2
        fi
        SELECTED_MODELS=()
        IFS=',' read -r -a raw_list <<< "$2"
        for item in ${raw_list[@]+"${raw_list[@]}"}; do
          cleaned="$(echo "${item}" | tr -d '[:space:]')"
          [[ -z "${cleaned}" ]] && continue
          if ! is_valid_model "${cleaned}"; then
            echo "Error: Unknown model '${cleaned}'. Valid keys: ${ALL_MODELS[*]}" >&2
            exit 2
          fi
          SELECTED_MODELS+=("${cleaned}")
        done
        if [[ ${#SELECTED_MODELS[@]} -eq 0 ]]; then
          echo "Error: --models list was empty." >&2
          exit 2
        fi
      fi
      shift 2
      ;;
    *)
      echo "Unknown option: $1 (run with --help for usage)" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${MODELS_DIR}" "${RAW_DIR}"

log_power_state() {
  local tag="$1"
  local ts
  ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  local power_line="unknown (non-macOS host)"
  if command -v pmset >/dev/null 2>&1; then
    power_line="$({ pmset -g batt 2>/dev/null || true; } | tr '\n' ' ' | tr -s '[:space:]' ' ' | sed 's/ $//')"
    if [[ -z "${power_line}" ]]; then
      power_line="unknown (pmset returned empty)"
    fi
  fi
  local msg="[${ts}] ${tag} | power: ${power_line}"
  echo "${msg}"
  if [[ "${DRY_RUN}" == "0" ]]; then
    echo "${msg}" >> "${SESSION_LOG}"
  fi
}

pick_python() {
  local candidate
  for candidate in python3.12 python3.11 python3; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      if "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        echo "${candidate}"
        return 0
      fi
    fi
  done
  return 1
}

# 1. Prerequisite checks & Python venv setup
echo "[1/5] Checking prerequisites (llama.cpp + Python 3.11/3.12 venv)..."

LLAMA_BIN=""
if command -v llama-completion >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-completion)"
elif command -v llama-cli >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-cli)"
fi

if [[ -z "${LLAMA_BIN}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Warning: neither 'llama-completion' nor 'llama-cli' found in PATH."
    echo "          On MacBook Air M2, install via: brew install llama.cpp"
  else
    echo "Error: llama.cpp binary ('llama-completion' or 'llama-cli') not found in PATH." >&2
    echo "Install on macOS Apple Silicon with Homebrew:" >&2
    echo "  brew install llama.cpp" >&2
    echo "Then verify with: llama-completion --version" >&2
    exit 1
  fi
else
  echo "  llama.cpp binary : ${LLAMA_BIN}"
fi

if [[ -x "${VENV_DIR}/bin/offload-opt" ]]; then
  PY="${VENV_DIR}/bin/python"
  CLI="${VENV_DIR}/bin/offload-opt"
else
  SYS_PY="$(pick_python || true)"
  if [[ -z "${SYS_PY}" ]]; then
    echo "Error: Python 3.10+ (recommended 3.11 or 3.12) is required." >&2
    echo "Install on macOS via: brew install python@3.12" >&2
    exit 1
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Would create Python venv at ${VENV_DIR} using ${SYS_PY} and install huggingface_hub, psutil, -e working/code"
    PY="${SYS_PY}"
    CLI=""
  else
    echo "  Creating isolated virtualenv at ${VENV_DIR} using ${SYS_PY}..."
    if command -v uv >/dev/null 2>&1; then
      uv venv --python "${SYS_PY}" "${VENV_DIR}"
      uv pip install --python "${VENV_DIR}/bin/python" huggingface_hub psutil -e working/code
    else
      "${SYS_PY}" -m venv "${VENV_DIR}"
      "${VENV_DIR}/bin/python" -m pip install --upgrade pip
      "${VENV_DIR}/bin/pip" install huggingface_hub psutil -e working/code
    fi
    PY="${VENV_DIR}/bin/python"
    CLI="${VENV_DIR}/bin/offload-opt"
  fi
fi

# Verify huggingface_hub is present in venv for live downloads
if [[ "${DRY_RUN}" == "0" && "${SKIP_DOWNLOAD}" != "1" ]]; then
  if ! "${PY}" -c "import huggingface_hub" >/dev/null 2>&1; then
    echo "  Installing huggingface_hub into ${VENV_DIR}..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "${PY}" huggingface_hub
    else
      "${VENV_DIR}/bin/pip" install huggingface_hub
    fi
  fi
fi

run_cli() {
  if [[ -n "${CLI}" && -x "${CLI}" ]]; then
    "${CLI}" "$@"
  else
    PYTHONPATH="working/code/src" "${PY}" -m offload_optimiser "$@"
  fi
}

# 2. Capture live hardware profile & macOS system metadata
echo "[2/5] Capturing hardware profile -> ${HW_JSON_PATH}"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Would write ${HW_JSON_PATH} via: offload-opt profile --device-id ${DEVICE_ID} --json"
  echo "[dry-run] Would write ${HW_SYS_PATH} with sw_vers, system_profiler SPHardwareDataType, sysctl, and pmset -g batt"
  run_cli profile --device-id "${DEVICE_ID}"
else
  run_cli profile --device-id "${DEVICE_ID}" --json > "${HW_JSON_PATH}"
  {
    echo "=== Captured UTC: $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
    echo ""
    echo "--- sw_vers ---"
    sw_vers 2>&1 || true
    echo ""
    echo "--- uname -a ---"
    uname -a 2>&1 || true
    echo ""
    echo "--- system_profiler SPHardwareDataType ---"
    system_profiler SPHardwareDataType 2>&1 | sed -E 's/(Serial Number \(system\)|Hardware UUID|Provisioning UDID): .*/\1: [REDACTED]/' || true
    echo ""
    echo "--- sysctl (Apple Silicon & memory) ---"
    for k in machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.memsize iogpu.wired_limit_mb vm.swapusage; do
      echo "${k}: $(sysctl -n "${k}" 2>&1 || true)"
    done
    echo ""
    echo "--- pmset -g batt ---"
    pmset -g batt 2>&1 || true
    echo ""
    echo "--- llama.cpp version ---"
    "${LLAMA_BIN}" --version 2>&1 || true
  } > "${HW_SYS_PATH}"
  echo "  Saved macOS hardware metadata -> ${HW_SYS_PATH}"
fi

# 3. Download selected ungated models & record exact manifest metadata
SELECTED_CSV="$(IFS=','; echo "${SELECTED_MODELS[*]}")"
echo "[3/5] Model suite selected: ${SELECTED_CSV}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Skipping model download. Would fetch Q4_K_M GGUFs into ${MODELS_DIR}/ and write ${MANIFEST_PATH}:"
  for key in "${SELECTED_MODELS[@]}"; do
    case "${key}" in
      qwen3-1.7b) echo "  - qwen3-1.7b  : Qwen/Qwen3-1.7B-GGUF (fallbacks: ggml-org/Qwen3-1.7B-GGUF, unsloth/Qwen3-1.7B-GGUF) [Q4_K_M, dense]" ;;
      qwen3-4b)   echo "  - qwen3-4b    : Qwen/Qwen3-4B-GGUF (fallback: unsloth/Qwen3-4B-GGUF) [Q4_K_M, dense]" ;;
      qwen3-8b)   echo "  - qwen3-8b    : Qwen/Qwen3-8B-GGUF@7c41481f (Qwen3-8B-Q4_K_M.gguf) [Q4_K_M, dense]" ;;
      olmoe-1b-7b) echo "  - olmoe-1b-7b : allenai/OLMoE-1B-7B-0125-Instruct-GGUF (fallback: bartowski/OLMoE-1B-7B-0125-Instruct-GGUF) [Q4_K_M, moe]" ;;
    esac
  done
elif [[ "${SKIP_DOWNLOAD}" == "1" ]]; then
  echo "  SKIP_DOWNLOAD=1 set; reusing local files in ${MODELS_DIR}/ and existing ${MANIFEST_PATH}."
else
  "${PY}" -u - "${SELECTED_CSV}" "${MODELS_DIR}" "${MANIFEST_PATH}" <<'PYEOF'
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi, hf_hub_download

selected = [s.strip() for s in sys.argv[1].split(",") if s.strip()]
models_dir = Path(sys.argv[2])
manifest_path = Path(sys.argv[3])
models_dir.mkdir(parents=True, exist_ok=True)

CATALOG = {
    "qwen3-1.7b": {
        "candidates": [
            ("Qwen/Qwen3-1.7B-GGUF", None),
            ("ggml-org/Qwen3-1.7B-GGUF", None),
            ("unsloth/Qwen3-1.7B-GGUF", None),
        ],
        "architecture": "dense",
        "quant": "Q4_K_M",
        "license": "Apache-2.0",
    },
    "qwen3-4b": {
        "candidates": [
            ("Qwen/Qwen3-4B-GGUF", None),
            ("unsloth/Qwen3-4B-GGUF", None),
        ],
        "architecture": "dense",
        "quant": "Q4_K_M",
        "license": "Apache-2.0",
    },
    "qwen3-8b": {
        "candidates": [
            # Exact pinned revision matching the Linux PC Phase 4a benchmark
            ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974"),
        ],
        "preferred_filename": "Qwen3-8B-Q4_K_M.gguf",
        "architecture": "dense",
        "quant": "Q4_K_M",
        "license": "Apache-2.0",
    },
    "olmoe-1b-7b": {
        "candidates": [
            ("allenai/OLMoE-1B-7B-0125-Instruct-GGUF", None),
            ("bartowski/OLMoE-1B-7B-0125-Instruct-GGUF", None),
        ],
        "architecture": "moe",
        "quant": "Q4_K_M",
        "license": "Apache-2.0",
    },
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def pick_q4km_file(files: list[str], preferred: str | None = None) -> str | None:
    if preferred and preferred in files:
        return preferred
    matches = [
        f for f in files
        if f.lower().endswith(".gguf") and "q4_k_m" in f.lower() and "mmproj" not in f.lower()
    ]
    if not matches:
        return None
    # Prefer top-level single-file GGUF over split shards
    matches.sort(key=lambda f: ("/" in f, "-00001-of-" in f.lower(), len(f)))
    return matches[0]

existing_by_id = {}
if manifest_path.exists():
    try:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in prev.get("models", []):
            if isinstance(entry, dict) and entry.get("id"):
                existing_by_id[entry["id"]] = entry
    except Exception:
        pass

api = HfApi()

for model_key in selected:
    spec = CATALOG[model_key]
    resolved_repo = None
    resolved_sha = None
    resolved_fname = None
    errors = []

    for repo_id, pinned_rev in spec["candidates"]:
        try:
            info = api.model_info(repo_id=repo_id, revision=pinned_rev)
            files = [s.rfilename for s in (info.siblings or [])]
            fname = pick_q4km_file(files, spec.get("preferred_filename"))
            if fname:
                resolved_repo = repo_id
                resolved_sha = pinned_rev or info.sha
                resolved_fname = fname
                break
            errors.append(f"{repo_id}: no Q4_K_M .gguf found")
        except Exception as exc:
            errors.append(f"{repo_id}: {exc}")

    if not resolved_repo or not resolved_fname:
        raise SystemExit(f"Failed to locate Q4_K_M GGUF for {model_key}: {'; '.join(errors)}")

    local_target = models_dir / resolved_fname
    if local_target.exists() and local_target.stat().st_size > 0:
        print(f"  [skip] {local_target} already present ({local_target.stat().st_size:,} bytes)")
    else:
        print(f"  [download] {resolved_repo}@{(resolved_sha or 'main')[:8]}/{resolved_fname}")
        hf_hub_download(
            repo_id=resolved_repo,
            revision=resolved_sha,
            filename=resolved_fname,
            local_dir=str(models_dir),
        )

    size_bytes = local_target.stat().st_size
    digest = sha256_file(local_target)
    rev_ref = resolved_sha or "main"
    existing_by_id[model_key] = {
        "id": model_key,
        "repo_id": resolved_repo,
        "repo_commit_sha": resolved_sha,
        "filename": resolved_fname,
        "format": "gguf",
        "architecture": spec["architecture"],
        "quant": spec["quant"],
        "license": spec["license"],
        "gated": False,
        "local_path": str(local_target),
        "download_url": f"https://huggingface.co/{resolved_repo}/resolve/{rev_ref}/{resolved_fname}",
        "size_bytes": size_bytes,
        "size_gib": round(size_bytes / (1024.0 ** 3), 3),
        "sha256": digest,
    }
    print(f"  [verified] {model_key}: {size_bytes:,} bytes | sha256={digest[:16]}...")

ordered_keys = [k for k in ("qwen3-1.7b", "qwen3-4b", "qwen3-8b", "olmoe-1b-7b") if k in existing_by_id]
manifest = {
    "manifest_version": "1.0",
    "device_id": "macbook-m2-8gb",
    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "models": [existing_by_id[k] for k in ordered_keys],
}
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"  Wrote exact download manifest -> {manifest_path}")
PYEOF
fi

if [[ "${FRESH}" == "1" && "${DRY_RUN}" == "0" ]]; then
  echo "  --fresh requested: clearing selected raw JSONL files..."
  for key in "${SELECTED_MODELS[@]}"; do
    rm -f "${RAW_DIR}/${DEVICE_ID}-${key}.jsonl"
  done
fi

# Helper to resolve local model path & repo_id from manifest (or defaults in dry-run)
resolve_model_entry() {
  local key="$1"
  local field="$2"
  "${PY}" - "${MANIFEST_PATH}" "${key}" "${field}" "${MODELS_DIR}" <<'PYEOF'
import json
from pathlib import Path
import sys

manifest_path = Path(sys.argv[1])
key = sys.argv[2]
field = sys.argv[3]
models_dir = Path(sys.argv[4])

DEFAULTS = {
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf", "dense"),
    "qwen3-4b": ("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "dense"),
    "qwen3-8b": ("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", "dense"),
    "olmoe-1b-7b": ("allenai/OLMoE-1B-7B-0125-Instruct-GGUF", "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf", "moe"),
}

if manifest_path.exists():
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for m in data.get("models", []):
            if m.get("id") == key:
                if field == "local_path":
                    print(m.get("local_path", str(models_dir / DEFAULTS[key][1])))
                elif field == "repo_id":
                    print(m.get("repo_id", DEFAULTS[key][0]))
                elif field == "arch":
                    print(m.get("architecture", DEFAULTS[key][2]))
                raise SystemExit(0)
    except Exception:
        pass

repo, fname, arch = DEFAULTS[key]
if field == "local_path":
    print(str(models_dir / fname))
elif field == "repo_id":
    print(repo)
elif field == "arch":
    print(arch)
PYEOF
}

# 4. Run 4-stage pruned offload optimization sequentially with thermal cooldowns
echo "[4/5] Running OffloadOptimiser across ${#SELECTED_MODELS[@]} model(s) (fanless M2 cooldown=${COOLDOWN_S}s)..."
log_power_state "session-start"

model_idx=0
total_models=${#SELECTED_MODELS[@]}
for key in "${SELECTED_MODELS[@]}"; do
  model_idx=$((model_idx + 1))
  model_path="$(resolve_model_entry "${key}" local_path)"
  repo_id="$(resolve_model_entry "${key}" repo_id)"
  arch="$(resolve_model_entry "${key}" arch)"
  out_jsonl="${RAW_DIR}/${DEVICE_ID}-${key}.jsonl"

  # Generous timeouts on 8 GB M2 Air (8B & OLMoE may exercise partial CPU / swap paths)
  probe_timeout=120
  verify_timeout=360
  if [[ "${key}" == "qwen3-8b" || "${key}" == "olmoe-1b-7b" ]]; then
    probe_timeout=180
    verify_timeout=420
  fi

  echo ""
  echo "=== Model ${model_idx}/${total_models}: ${key} (${arch}, llama.cpp Metal) ==="
  log_power_state "before-${key}"

  opt_args=(
    optimize
    --model "${model_path}"
    --repo-id "${repo_id}"
    --backend llama.cpp
    --device-id "${DEVICE_ID}"
    --arch "${arch}"
    --ctx-size 4096
    --n-prompt 512
    --n-gen 128
    --warmup 1
    --repetitions 3
    --probe-timeout "${probe_timeout}"
    --timeout "${verify_timeout}"
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Output JSONL: ${out_jsonl}"
    run_cli "${opt_args[@]}" --dry-run
  else
    run_cli "${opt_args[@]}" --sha256 --output "${out_jsonl}"
    log_power_state "after-${key}"
    if [[ "${model_idx}" -lt "${total_models}" && "${COOLDOWN_S}" -gt 0 ]]; then
      echo "  [cooldown] Resting ${COOLDOWN_S}s for fanless MacBook Air M2 thermal recovery..."
      sleep "${COOLDOWN_S}"
    fi
  fi
done

log_power_state "session-end"

# 5. Analyze all MacBook JSONL outputs
echo ""
echo "[5/5] Generating MacBook Air M2 (8 GB) Pareto analysis..."
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Would run: offload-opt analyze ${RAW_DIR}/${DEVICE_ID}-*.jsonl --format markdown --all-runs > working/benchmarks/summary-${DEVICE_ID}.md"
  echo "[dry-run] Would run: offload-opt analyze ${RAW_DIR}/${DEVICE_ID}-*.jsonl --format json > working/benchmarks/summary-${DEVICE_ID}.json"
  echo "Dry run complete."
  exit 0
fi

RAW_FILES=()
for key in "${ALL_MODELS[@]}"; do
  f="${RAW_DIR}/${DEVICE_ID}-${key}.jsonl"
  if [[ -s "${f}" ]]; then
    RAW_FILES+=("${f}")
  fi
done

if [[ ${#RAW_FILES[@]} -eq 0 ]]; then
  echo "Warning: No non-empty ${RAW_DIR}/${DEVICE_ID}-*.jsonl files found to analyze." >&2
  exit 1
fi

run_cli analyze "${RAW_FILES[@]}" --format markdown --all-runs > "working/benchmarks/summary-${DEVICE_ID}.md"
run_cli analyze "${RAW_FILES[@]}" --format json > "working/benchmarks/summary-${DEVICE_ID}.json"

echo "Done! Generated:"
echo "  - ${HW_JSON_PATH}"
echo "  - ${HW_SYS_PATH}"
echo "  - ${MANIFEST_PATH}"
echo "  - ${RAW_FILES[*]}"
echo "  - working/benchmarks/summary-${DEVICE_ID}.md"
echo "  - working/benchmarks/summary-${DEVICE_ID}.json"
