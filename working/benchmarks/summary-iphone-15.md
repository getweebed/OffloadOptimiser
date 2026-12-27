# OffloadOptimiser Multi-Target Analysis Report

- **Targets partitioned:** 3 `(device.id, model.filename)` pairs (6 total runs, 6 ok)

---

## Target: `iphone-15` · `Qwen3-1.7B-Q4_K_M.gguf`

- **Total runs:** 3 (3 ok, 0 failed)
- **Status breakdown:** {'ok': 3}

### Recommended Pareto-Optimal Configurations

| Objective | Backend | Strategy | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM (MiB) | Peak RSS (MiB) | Run ID |
|---|---|---|---:|---:|---:|---:|---:|---|
| Fastest Decode | llama.cpp | `mobile_metal_kv_q8` | 35.09 | — | 139.00 | — | — | `20261227t061303146530z-iphone-15-qwen3-1-7b-q4_k_m-pocketpal-ai-mobile_metal_kv_q8` |
| Fastest Prefill / Lowest TTFT | llama.cpp | `mobile_metal_kv_q8` | 35.09 | — | 139.00 | — | — | `20261227t061303146530z-iphone-15-qwen3-1-7b-q4_k_m-pocketpal-ai-mobile_metal_kv_q8` |
| Lowest Peak Memory | — | — | — | — | — | — | — | — |

### Non-Dominated Pareto Frontier

- **`mobile_metal_kv_q8`** (llama.cpp): decode=35.09 tok/s, ttft=139.00 ms, vram=— MiB, rss=— MiB
  - Command: `manual:pocketpal-ai model=Qwen3-1.7B-Q4_K_M.gguf ctx=2048 n_gpu_layers=99 cache_type_k=q8_0 cache_type_v=q8_0 mmap=True`

### All Runs

| Run ID | Backend | Strategy | Status | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|---:|
| `20261227t061303145737z-iphone-15-qwen3-1-7b-q4_k_m-pocketpal-ai-mobile_metal_gguf` | llama.cpp | `mobile_metal_gguf` | ok | 34.92 | — | 278.00 | — | — |
| `20261227t061303146436z-iphone-15-qwen3-1-7b-q4_k_m-pocketpal-ai-mobile_cpu_only` | llama.cpp | `mobile_cpu_only` | ok | 24.46 | — | 420.00 | — | — |
| `20261227t061303146530z-iphone-15-qwen3-1-7b-q4_k_m-pocketpal-ai-mobile_metal_kv_q8` | llama.cpp | `mobile_metal_kv_q8` | ok | 35.09 | — | 139.00 | — | — |

---

## Target: `iphone-15` · `SmolLM2-1.7B-Instruct-Q4_K_M.gguf`

- **Total runs:** 1 (1 ok, 0 failed)
- **Status breakdown:** {'ok': 1}

### Recommended Pareto-Optimal Configurations

| Objective | Backend | Strategy | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM (MiB) | Peak RSS (MiB) | Run ID |
|---|---|---|---:|---:|---:|---:|---:|---|
| Fastest Decode | llama.cpp | `mobile_metal_gguf` | 34.20 | — | 310.00 | — | — | `20261227t061303146604z-iphone-15-smollm2-1-7b-instruct-q4_k_m-pocketpal-ai-mobile_metal_gguf` |
| Fastest Prefill / Lowest TTFT | llama.cpp | `mobile_metal_gguf` | 34.20 | — | 310.00 | — | — | `20261227t061303146604z-iphone-15-smollm2-1-7b-instruct-q4_k_m-pocketpal-ai-mobile_metal_gguf` |
| Lowest Peak Memory | — | — | — | — | — | — | — | — |

### Non-Dominated Pareto Frontier

- **`mobile_metal_gguf`** (llama.cpp): decode=34.20 tok/s, ttft=310.00 ms, vram=— MiB, rss=— MiB
  - Command: `manual:pocketpal-ai model=SmolLM2-1.7B-Instruct-Q4_K_M.gguf ctx=2048 n_gpu_layers=99 cache_type_k=f16 cache_type_v=f16 mmap=True`

### All Runs

| Run ID | Backend | Strategy | Status | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|---:|
| `20261227t061303146604z-iphone-15-smollm2-1-7b-instruct-q4_k_m-pocketpal-ai-mobile_metal_gguf` | llama.cpp | `mobile_metal_gguf` | ok | 34.20 | — | 310.00 | — | — |

---

## Target: `iphone-15` · `Qwen3-4B-Q4_K_M.gguf`

- **Total runs:** 2 (2 ok, 0 failed)
- **Status breakdown:** {'ok': 2}

### Recommended Pareto-Optimal Configurations

| Objective | Backend | Strategy | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM (MiB) | Peak RSS (MiB) | Run ID |
|---|---|---|---:|---:|---:|---:|---:|---|
| Fastest Decode | llama.cpp | `mobile_metal_ctx1024_kv_q4` | 14.99 | — | 685.00 | — | — | `20261227t061303146682z-iphone-15-qwen3-4b-q4_k_m-pocketpal-ai-mobile_metal_ctx1024_kv_q4` |
| Fastest Prefill / Lowest TTFT | llama.cpp | `mobile_metal_gguf` | 14.45 | — | 679.00 | — | — | `20261227t061303146644z-iphone-15-qwen3-4b-q4_k_m-pocketpal-ai-mobile_metal_gguf` |
| Lowest Peak Memory | — | — | — | — | — | — | — | — |

### Non-Dominated Pareto Frontier

- **`mobile_metal_ctx1024_kv_q4`** (llama.cpp): decode=14.99 tok/s, ttft=685.00 ms, vram=— MiB, rss=— MiB
  - Command: `manual:pocketpal-ai model=Qwen3-4B-Q4_K_M.gguf ctx=1024 n_gpu_layers=99 cache_type_k=q4_0 cache_type_v=q4_0 mmap=True`
- **`mobile_metal_gguf`** (llama.cpp): decode=14.45 tok/s, ttft=679.00 ms, vram=— MiB, rss=— MiB
  - Command: `manual:pocketpal-ai model=Qwen3-4B-Q4_K_M.gguf ctx=2048 n_gpu_layers=99 cache_type_k=f16 cache_type_v=f16 mmap=True`

### All Runs

| Run ID | Backend | Strategy | Status | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|---:|
| `20261227t061303146644z-iphone-15-qwen3-4b-q4_k_m-pocketpal-ai-mobile_metal_gguf` | llama.cpp | `mobile_metal_gguf` | ok | 14.45 | — | 679.00 | — | — |
| `20261227t061303146682z-iphone-15-qwen3-4b-q4_k_m-pocketpal-ai-mobile_metal_ctx1024_kv_q4` | llama.cpp | `mobile_metal_ctx1024_kv_q4` | ok | 14.99 | — | 685.00 | — | — |
