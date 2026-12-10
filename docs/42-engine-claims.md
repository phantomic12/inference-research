# 42 — Engine claims, verified against upstream

Every engine-capability sentence on this site ultimately traces to one of two
places: `compatibility.json` → `engine_info` (built by
`tools/build_joined_views.py` from `data/engines/*.json`
`supported_backends` / `best_for` / `avoid_for`), and the recommendation join
in `tools/pick_index.py` (`engine_for()` + the `LADDER` quant labels in
`pick.json`). This document checks both against the upstream projects'
primary documentation, checked 2026-12-10. A claim that could not be found
in an upstream source is marked UNVERIFIED, never inferred.

Verdicts: **CONFIRMED** — upstream source states it. **PARTIAL** — true only
with a platform, format, or maturity qualifier the site does not currently
print. **WRONG** — upstream source contradicts it. **UNVERIFIED** — no
primary source found; the site should not print it until one exists.

This is a documentation audit only. No engine was installed or run, so
nothing here is a runtime measurement.

## Summary counts

41 claims checked: **15 CONFIRMED, 15 PARTIAL, 9 WRONG, 2 UNVERIFIED.**

| Engine area | CONFIRMED | PARTIAL | WRONG | UNVERIFIED | Rows |
|---|---|---|---|---|---|
| llama.cpp | 6 | 1 | 1 | 0 | 8 |
| vLLM | 3 | 5 | 2 | 1 | 11 |
| SGLang | 2 | 5 | 0 | 1 | 8 |
| MLX / MLX-LM | 2 | 2 | 1 | 0 | 5 |
| ExLlamaV3 | 2 | 2 | 1 | 0 | 5 |
| pick.json join (cross-engine) | 0 | 0 | 4 | 0 | 4 |
| **Total** | **15** | **15** | **9** | **2** | **41** |

## Verification table

"Site claim" is the claim as `engine_info` / `pick.json` currently states or
implies it. Source labels link to the full upstream URL.

### llama.cpp

| # | Site claim | Platform / backend | Quant formats | Verdict | Source | What the source says |
|---|---|---|---|---|---|---|
| L1 | Runs on NVIDIA GPUs | CUDA | GGUF | CONFIRMED | [llama.cpp build.md, CUDA](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | Build docs have a dedicated CUDA section: "This provides GPU acceleration using an NVIDIA GPU." |
| L2 | Runs on AMD GPUs via ROCm/HIP | HIP (ROCm) | GGUF | CONFIRMED | [llama.cpp build.md, HIP](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | HIP section: "This provides GPU acceleration on HIP-supported AMD GPUs. Make sure to have ROCm installed," with `GPU_TARGETS=gfx1100` (RX 7900XTX/XT/GRE) as the worked example. |
| L3 | Runs on any Vulkan GPU | Vulkan | GGUF | CONFIRMED | [llama.cpp build.md, Vulkan](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | Vulkan section builds with `-DGGML_VULKAN=ON` on Windows/Linux/macOS and offloads with `-ngl 99`; the feature matrix lists Vulkan for K-quants, I-quants, MoE and Flash Attention. Note: "Generally the CUDA or ROCM backends are faster than Vulkan." |
| L4 | Runs on Intel GPUs via SYCL, on par with CUDA/HIP | SYCL | GGUF (K-quants) | PARTIAL | [llama.cpp SYCL backend doc](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) and [feature matrix](https://github.com/ggml-org/llama.cpp/wiki/Feature-matrix) | SYCL is "primarily designed for Intel GPUs" with a verified-device list (Max 1550/1100, Flex 170, Arc A770/A730M/A750, Arc B580, Meteor/Arrow/Lunar Lake iGPUs). The feature matrix marks SYCL I-quants "Partial", MoE and Flash Attention unknown ("❓"), multi-GPU sequential only. The 2026.02 release note in the same doc removes NVIDIA/AMD SYCL support because the oneAPI plugins are unavailable. |
| L5 | Runs on Apple Silicon | Metal | GGUF | CONFIRMED | [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md) | "Apple silicon is a first-class citizen — optimized via ARM NEON, Accelerate and Metal frameworks"; supported-backends table lists Metal → Apple Silicon. |
| L6 | Runs on x86 CPU with AVX-512 | CPU (AVX/AVX2/AVX512/AMX) | GGUF | CONFIRMED | [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md) | README lists "AVX, AVX2, AVX512 and AMX support for x86 architectures" (plus NEON and RISC-V paths). The site's `cpu-avx512` label is one slice of a wider CPU story, not a requirement. |
| L7 | Weight format is GGUF only | all backends above | GGUF (1.5–8 bit) | CONFIRMED | [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md) | "`llama.cpp` requires the model to be stored in the GGUF file format. Models in other data formats can be converted to GGUF using the `convert_*.py` scripts." Quantization menu is GGUF-internal: "1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization." |
| L8 | Loads EXL2/EXL3, NVFP4/MXFP4 or safetensors checkpoints directly | all | EXL3/AWQ/safetensors | WRONG | [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md) | Same GGUF-requirement sentence as L7: foreign containers are conversion *inputs*, not loadable formats. This matters because `data/engines/llama-cpp.json` currently lists `supported_formats: [gguf, nvfp4, mxfp4, exl2, exl3, safetensors]` — those entries describe conversion sources (and at most GGUF-internal types), not formats the engine opens. |

### vLLM

| # | Site claim | Platform / backend | Quant formats | Verdict | Source | What the source says |
|---|---|---|---|---|---|---|
| V1 | Broad quant coverage on NVIDIA | CUDA | AWQ, GPTQ, Marlin, FP8, NVFP4 | CONFIRMED | [vLLM quantization](https://docs.vllm.ai/en/stable/features/quantization/) and [GPU install](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) | Supported format list includes AutoAWQ, GPTQModel, LLM Compressor FP8 W8A8 / INT4 W4A16 / INT8, NVIDIA Model Optimizer. Hardware floor: "compute capability 7.5 or higher", Linux, no native Windows (WSL). Marlin rows are Turing-and-newer. |
| V2 | ROCm is a supported platform | ROCm | — | CONFIRMED | [vLLM GPU install](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) | "vLLM supports AMD GPUs with ROCm 6.3 or above," prebuilt wheels per ROCm variant; named hardware includes MI200s (gfx90a), MI300 (gfx942), MI350 (gfx950), Radeon RX 7900 (gfx1100/1101), RX 9000 (gfx1200/1201), Ryzen AI MAX/300. |
| V3 | ROCm parity: same quants/features as CUDA | ROCm | AWQ, GPTQ, Marlin | WRONG | [vLLM quantization hardware table](https://docs.vllm.ai/en/stable/features/quantization/) | The upstream compatibility table marks AWQ ❌, GPTQ ❌ and Marlin ❌ on AMD GPUs. There is no ROCm parity claim to make; the site's own vLLM `avoid_for` already half-says this ("AMD GPUs when you need … Marlin-kernel quantizations") but `best_for` still advertises unqualified "broad quantization coverage" and pick assigns vLLM to AMD at the AWQ rung (row P4). |
| V4 | FP8 runs on AMD | ROCm | FP8 W8A8 (llm-compressor) | CONFIRMED | [vLLM quantization hardware table](https://docs.vllm.ai/en/stable/features/quantization/) | llm-compressor FP8 (W8A8) is the one quant row marked ✅ on AMD GPU (plus Ada/Hopper on NVIDIA; ❌ Turing/Ampere for W8A8). GGUF is also ✅ on AMD in the same table. |
| V5 | TPU is a supported platform | TPU | — | PARTIAL | [vLLM platforms API](https://docs.vllm.ai/en/stable/api/vllm/platforms/) and [vLLM TPU feature matrix](https://docs.vllm.ai/projects/tpu/en/stable/recommended_models_features/) | TPU exists as a first-class platform enum, but it is delivered by the separate tpu-inference / vllm-torchtpu projects, and the TPU docs say the unified backend is still landing components: "we recommend starting from this list of stress tested models." `engine_info` for vLLM does not list `tpu` at all today — adding it unqualified would overstate maturity. |
| V6 | TPU quantization works in released wheels | TPU | AWQ, FP8, NVFP4, MXFP4 | UNVERIFIED | [vLLM TPU feature matrix](https://docs.vllm.ai/projects/tpu/en/stable/recommended_models_features/) | The TPU quantization table covers mxfp4, compressed-tensor FP8, AWQ, INT8 and modelopt_fp4, but every Flax/Torchax cell is "❓ Untested", and the table "only tests checkpoint loading compatibility." No released-wheel support statement was found; do not claim it. |
| V7 | CPU backend is `cpu-avx512` | CPU (x86_64, ARM, s390x) | AWQ, GPTQ, INT8 W8A8 | PARTIAL | [vLLM CPU install](https://docs.vllm.ai/en/v0.28.0/getting_started/installation/cpu/) and [quantization table](https://docs.vllm.ai/en/stable/features/quantization/) | x86 CPU requires "CPU flags: `avx512f` (Recommended), `avx2` (Limited features)"; AMD needs Zen 4+ for AVX512. Quant table: AWQ/GPTQ ✅ on x86 CPU, ❌ on Arm; INT8 W8A8 ✅ on both. `cpu-avx512` as a backend name hides the AVX2 tier and the non-x86 variants. |
| V8 | Intel GPU (XPU) support | XPU | AWQ, GPTQ | PARTIAL | [vLLM GPU install](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) | "vLLM initially supports basic model inference and serving on Intel GPU platform," hardware listed as Intel Data Center GPU / Arc GPU, requiring the separate `vllm-xpu-kernels` package and Python 3.14. Quant table marks AWQ/GPTQ ✅ on Intel GPU but Marlin/FP8 ❌. "Basic" is the upstream word; do not present it as parity. |
| V9 | Upstream vLLM includes a Metal backend | Metal | — | WRONG | [vLLM GPU install, Apple Silicon](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) | "For GPU-accelerated inference on Apple Silicon, use vLLM-Metal, a community-maintained hardware plugin that uses MLX as the compute backend" — a separate package (`vllm-metal`), installed separately, working with mlx-community models. `engine_info` currently lists `metal` under **vllm** as well as under the separate `vllm-metal` entry; the vLLM entry is the wrong one. |
| V10 | NVFP4 is supported | CUDA (mainly) | NVFP4 / FP4 | PARTIAL | [vLLM ModelOpt quant](https://docs.vllm.ai/en/latest/features/quantization/modelopt/) and [quantization fallbacks](https://docs.vllm.ai/en/stable/features/quantization/) | ModelOpt NVFP4 checkpoints are supported (`modelopt_fp4`), and vLLM "selects a GEMM kernel automatically … (CUTLASS, FlashInfer, Marlin, and others). On GPUs without a supported native FP4 GEMM kernel, vLLM falls back to weight-only (W4A16) execution via Marlin and logs a warning." Native FP4 is a Blackwell-class path; everywhere else it is a fallback. |
| V11 | FP8 checkpoints run as FP8 (W8A8) on Ampere cards such as the RTX 3090 | CUDA, SM 8.0/8.6 | FP8 W8A8 | PARTIAL | [vLLM quantization hardware table](https://docs.vllm.ai/en/stable/features/quantization/) | FP8 W8A8 is ✅ only on Ada, Hopper and AMD; Ampere is ❌. The fallback section explains what happens instead: vLLM defaults to a weight-only kernel "so W8A8 runs as W8A16", logging one warning (set `VLLM_STRICT_QUANT_SCHEME=1` to forbid it). An FP8 file loading on a 3090 is not evidence it ran W8A8. |

### SGLang

| # | Site claim | Platform / backend | Quant formats | Verdict | Source | What the source says |
|---|---|---|---|---|---|---|
| S1 | Runs on NVIDIA GPUs | CUDA 13 | FP8, AWQ, GPTQ-Marlin, NVFP4 | CONFIRMED | [SGLang install](https://docs.sglang.io/docs/get-started/install) | Install docs target "Linux with NVIDIA GPUs" and require CUDA 13: "CUDA 12 (`cu129`) wheels and images were retired … SGLang 0.5.19 is the last release with a CUDA 12 lane." The existing `avoid_for` CUDA-12 warning is correct and should stay. |
| S2 | Runs on AMD Instinct GPUs via ROCm | ROCm (CDNA) | FP8, AWQ, MXFP4, petit_nvfp4 | CONFIRMED | [SGLang AMD GPUs](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) and [SGLang README](https://github.com/sgl-project/sglang/blob/main/README.md) | AMD page documents source + Docker installs (`all_hip`, `rocm.Dockerfile`) worked through MI300X system tuning; README hardware table lists "Instinct MI300X, MI325X, MI350X, MI355X". Quantization page: FP8 via Aiter/Triton, AWQ via Triton dequant, MXFP4 on CDNA3/CDNA4 with `SGLANG_USE_AITER=1`, NVFP4 via `petit_nvfp4`. |
| S3 | Runs on consumer AMD Radeon via ROCm | ROCm (RDNA) | — | UNVERIFIED | [SGLang AMD GPUs](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) | No primary SGLang source found that lists consumer Radeon support; the AMD guide and README table are Instinct/CDNA-focused (a separate gfx1151 Strix Halo image exists, with AITER disabled). The current `avoid_for` line — "Consumer AMD Radeon cards, which are not in the documented support list" — is the right posture. `engine_info.supported_backends: [rocm]` without that qualifier overclaims. |
| S4 | Runs on Google TPU, including quantization | TPU | quantization "in development" (JAX path) | PARTIAL | [SGLang TPU docs](https://docs.sglang.io/docs/hardware-platforms/tpu) | Two distinct backends: SGLang-TorchTPU (TPU7x Ironwood, PyTorch/Pallas) and SGL-JAX (TPU v6e/v7). The SGL-JAX feature matrix marks Quantization 🚧 "In development" and Multi-LoRA 🚧. Platform yes; quant maturity split by backend. |
| S5 | Runs on Intel GPUs (XPU) | XPU | MXFP4/FP8 MoE (Xe2/BMG) | PARTIAL | [SGLang XPU docs](https://docs.sglang.io/docs/hardware-platforms/xpu) | "SGLang is optimized for Intel Arc Pro B-Series and Arc B-Series Graphics"; installation is source-only ("Currently SGLang XPU only supports installation from source") with version-pin caveats, or a Docker image with an `-xpu` tag suffix. Real, but Arc B-series and source-build scoped — not "Intel GPU" generally. |
| S6 | CPU backend is `cpu-avx512` | CPU (Intel Xeon + AMX) | BF16, INT8 W8A8, FP8 | PARTIAL | [SGLang CPU servers](https://docs.sglang.io/docs/hardware-platforms/cpu_server) | "SGLang is enabled and optimized on the CPUs equipped with Intel AMX Instructions, which are 4th generation or newer Intel Xeon Scalable Processors," served via `-xeon` Docker images or a dedicated `pyproject_cpu.toml` build. The LMSYS write-up adds: "The current CPU native backend only supports CPUs with Intel AMX support, slow performance are expected for other x86 platforms." Labelling this `cpu-avx512` invites exactly the wrong inference. |
| S7 | Runs on Apple Silicon via Metal/MLX | Metal / MLX | — | PARTIAL | [SGLang README](https://github.com/sgl-project/sglang/blob/main/README.md) | The README supported-hardware table lists "Apple Silicon — Macs via Metal / MLX". No dedicated setup guide was found in the SGLang docs tree alongside the CUDA/ROCm/TPU/XPU/CPU pages, so treat this as an upstream-listed platform, not a documented serving path. |
| S8 | AWQ/GPTQ/FP8/NVFP4 available uniformly | NVIDIA + AMD | see notes | PARTIAL | [SGLang quantization compatibility](https://docs.sglang.io/docs/advanced_features/quantization) | The matrix is platform-split: plain `gptq` is "Removed on NVIDIA GPUs — use `gptq_marlin` instead" (and on AMD it is Triton W4A16, linear layers only); `awq_marlin`/`gptq_marlin`/`gguf`/`modelopt_*` are NVIDIA-only; NVFP4 is `modelopt_fp4` on NVIDIA vs `petit_nvfp4` on AMD; FP8 and AWQ are the genuinely cross-vendor rows. |

### MLX / MLX-LM

| # | Site claim | Platform / backend | Quant formats | Verdict | Source | What the source says |
|---|---|---|---|---|---|---|
| M1 | Runs on Apple Silicon (Metal GPU + unified memory) | Metal (Apple silicon) | MLX safetensors quants | CONFIRMED | [MLX-LM README](https://github.com/ml-explore/mlx-lm), [MLX install](https://ml-explore.github.io/mlx/build/html/install.html) | MLX-LM: "a Python package for generating text and fine-tuning large language models on Apple silicon with MLX." MLX install for macOS requires Apple silicon, macOS ≥ 14.0. |
| M2 | "Non-Apple hardware, without exception" | Linux CUDA / Linux CPU | — | PARTIAL | [MLX install](https://ml-explore.github.io/mlx/build/html/install.html) and [MLX-on-CUDA discussion](https://github.com/ml-explore/mlx/discussions/2422) | The MLX *framework* now ships non-Apple builds: `pip install mlx[cuda12]`/`mlx[cuda13]` (Linux, SM ≥ 7.5) and `mlx[cpu]` (Linux CPU-only). But the maintainer's CUDA announcement lists missing operations including "Quantized matrix-vector and matrix-matrix operations", with no silent CPU fallback ("it will crash for missing ops"). So "without exception" is outdated for MLX, while quantized MLX-LM serving on Linux CUDA is not a supported path today either. Both halves need printing. |
| M3 | Quantization support (site lists only 4-bit/8-bit/bf16 MLX formats) | Apple silicon | affine 2–8 bit + mxfp4/mxfp8/nvfp4 | CONFIRMED | [MLX-LM utils](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/utils.py) | MLX quantization modes in code: `affine` (bits 2,3,4,5,6,8), `mxfp4` (4-bit, group 32), `mxfp8` (8-bit, group 32), `nvfp4` (4-bit, group 16) — see `infer_quant_config` and `_compressed_tensors_quantization`, which maps packed `format`s to exactly these modes and rejects e.g. float-quantized (FP8) containers. The site record's format list is narrower than the engine. |
| M4 | Loads foreign AWQ/GPTQ checkpoints | Apple silicon | AWQ/GPTQ 4-bit only | PARTIAL | [MLX-LM utils](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/utils.py) | `_transform_awq_weights` unpacks/transposes/repacks AutoAWQ/GPTQ weights to MLX layout, but hard-fails otherwise: `Only {bits=} is supported for AutoAWQ/GPTQ models` unless bits == 4, and any `.g_idx` key raises "non-contiguous group indices are not currently supported. Please use a model without g_idx or re-quantize." |
| M5 | Loads GGUF checkpoints (Q4_K_M, Q6_K, …) | Apple silicon | GGUF | WRONG | [MLX-LM README](https://github.com/ml-explore/mlx-lm) | MLX-LM consumes MLX-format safetensors (converted with `mlx_lm.convert` / `mlx_lm.convert --quantize`) and MLX-community repos such as `…-4bit`; GGUF appears nowhere in its loading paths. Row P3/P4 show pick nevertheless assigns MLX GGUF labels on Apple hardware. |

### ExLlamaV3

| # | Site claim | Platform / backend | Quant formats | Verdict | Source | What the source says |
|---|---|---|---|---|---|---|
| E1 | Runs on modern NVIDIA consumer GPUs | CUDA | EXL3 (+ HF safetensors) | CONFIRMED | [ExLlamaV3 README](https://github.com/turboderp-org/exllamav3) | "ExLlamaV3 is an inference library for running local LLMs on modern consumer GPUs (NVIDIA with CUDA, AMD with ROCm)." Supported GPUs: "NVIDIA (CUDA, Linux and Windows): Turing (`sm_75`) and newer"; PyTorch CUDA 12.4+. |
| E2 | CUDA-only; avoid AMD hardware | ROCm | EXL3 | WRONG | [ExLlamaV3 README, installation](https://github.com/turboderp-org/exllamav3) | The same README documents a ROCm build end-to-end (ROCm 10.0+ PyTorch from AMD's index, `+rocmXX` release wheels, `PYTORCH_ROCM_ARCH` targets) and lists "AMD (ROCm, Linux): RDNA (`gfx10`) and newer." The site record's `avoid_for: ["AMD, Intel, or Apple hardware."]` contradicts upstream and must be corrected (Intel/Apple remain unsupported). |
| E3 | ROCm support covers AMD datacenter cards | ROCm (RDNA only) | EXL3 | CONFIRMED | [ExLlamaV3 README](https://github.com/turboderp-org/exllamav3) | Supported with a hard exclusion: "The kernels require wave32, so CDNA (Instinct) GPUs are not supported." RDNA yes, Instinct no — the opposite split from SGLang/vLLM ROCm. |
| E4 | EXL3 is a 3–6 bpw format | CUDA / ROCm | EXL3 | PARTIAL | [EXL3 conversion doc](https://github.com/turboderp-org/exllamav3/blob/master/doc/convert.md) | `-b / --bits` is a *float*: "Target average number of bits per weight," with a worked example at 3.75 bpw and per-tensor overrides (`--head_bits`, `--embed_bits`, … 1–8). Published turboderp ladders run 1.40–6.00 bpw self-calibrated and include an explicit 8.00 bpw quant. 3–6 bpw is the common published range, not a format bound. |
| E5 | CPU AVX2/AVX512 is a full CPU inference backend | CPU (offload) | EXL3 | PARTIAL | [ExLlamaV3 README](https://github.com/turboderp-org/exllamav3) | Feature list: "**CPU offloading** — Allows large MoE models to run with limited GPU resources. AVX2 and AVX512 support." The CPU path is an offload target beside a CUDA/ROCm GPU, matching the record's own `avoid_for` ("only as an offload target for MoE, not as the primary engine") — listing `cpu-avx512`/`cpu-avx2` flatly in `supported_backends` loses that qualifier. |

### The pick.json join (downstream claims)

These rows audit what `tools/pick_index.py` prints, not upstream support.
`engine_for()` returns `mlx-lm` for Apple, `vllm` for NVIDIA/AMD/Intel when
concurrency > 1, else `llamacpp`; the quant label comes from one shared
`LADDER` for every engine: `FP8 / Q8_0`, `Q6_K`, `Q5_K_M`,
`Q4_K_M / AWQ-4bit`, `Q3_K_M (3.5 bpw)`.

| # | Site claim | Platform / backend | Quant formats | Verdict | Source | What the source says |
|---|---|---|---|---|---|---|
| P1 | "Q4_K_M / AWQ-4bit" names one runnable artifact for the assigned engine | llama.cpp **or** vLLM | GGUF Q4_K_M vs AWQ safetensors | WRONG | [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md), [vLLM quantization](https://docs.vllm.ai/en/stable/features/quantization/) | These are different files for different engines: llama.cpp requires GGUF (L7); vLLM loads AWQ/Marlin safetensors checkpoints (V1), with GGUF as a separate, narrower path (✅ CUDA/AMD only in the vLLM table). One label spanning both tells the reader either file works in either engine. It does not. |
| P2 | "FP8 / Q8_0" names one runnable artifact for the assigned engine | llama.cpp **or** vLLM | GGUF Q8_0 vs FP8 E4M3 | WRONG | [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md), [vLLM ModelOpt FP8](https://docs.vllm.ai/en/latest/features/quantization/modelopt/) | Q8_0 is a GGUF type; FP8 checkpoints are per-tensor/block-scaled E4M3 safetensors with their own kernel and activation-scheme rules (V11). Same conflation as P1, one rung up. |
| P3 | Apple answers run MLX at GGUF quant labels (`Q6_K`, `FP8 / Q8_0`) | Apple Silicon / MLX-LM | GGUF labels on MLX | WRONG | [MLX-LM README](https://github.com/ml-explore/mlx-lm), [MLX-LM utils](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/utils.py) | Engine choice is right (M1), format labels are not: MLX quants are affine/block-float safetensors (M3), MLX-LM does not open GGUF (M5). In the current pick.json every Apple result carries a GGUF-style label. |
| P4 | AMD and Intel answers at concurrency > 1 run vLLM at the shared ladder labels | ROCm / XPU + vLLM | AWQ rung; GGUF rungs | WRONG | [vLLM quantization hardware table](https://docs.vllm.ai/en/stable/features/quantization/) | On AMD, AWQ/GPTQ/Marlin are ❌ (V3) — only FP8 W8A8 and GGUF are ✅. On Intel GPU, GGUF is ❌ and FP8 is ❌ (V8). Yet pick assigns vLLM to both vendors whenever concurrency > 1, with the same GGUF/AWQ labels — e.g. AMD `few`/`team` results include `Q4_K_M / AWQ-4bit` and `Q5_K_M` rows, Intel `few`/`team` results include vLLM `Q3_K_M` rows. (NVIDIA and CPU rows of the same ladder are fine: V1, L6.) |

## Claims the site should NOT make

1. **Do not present a pick quant label as a downloadable file for the
   assigned engine.** `Q4_K_M / AWQ-4bit` and `FP8 / Q8_0` conflate a GGUF
   file (llama.cpp) with a safetensors checkpoint (vLLM/SGLang) and an MLX
   safetensors quant (MLX-LM). Labels must be per-engine: GGUF names for
   llama.cpp, AWQ/FP8 checkpoint names for vLLM/SGLang, MLX affine names
   for MLX.
2. **Do not claim ROCm parity for vLLM.** Upstream marks AWQ, GPTQ and
   Marlin ❌ on AMD GPUs; FP8 W8A8 and GGUF are the ✅ rows. "Broad
   quantization coverage" must be scoped to NVIDIA (and, per-format, Intel
   GPU / x86 CPU).
3. **Do not list `metal` as an upstream vLLM backend.** Apple Silicon in
   vLLM is the separate community plugin vLLM-Metal (MLX compute backend,
   mlx-community models). Keep it only as the existing `vllm-metal` entry.
4. **Do not call SGLang's CPU path `cpu-avx512`, and do not imply generic
   x86 CPU support.** The documented backend is Intel AMX Xeon Scalable
   (4th gen+); other x86 is explicitly "slow performance expected."
5. **Do not claim ExLlamaV3 is CUDA-only, and do not bound EXL3 to
   3–6 bpw.** ROCm/RDNA support is documented upstream (CDNA/Instinct
   excluded), and EXL3 bitrate is a float target with published quants
   from 1.40 to 8.00 bpw.
6. **Do not claim MLX is Apple-only "without exception", and do not claim
   MLX-LM quantized serving on Linux CUDA.** MLX framework ships Linux
   CUDA/CPU builds, but quantized matmul ops are missing on the CUDA
   backend and crash rather than fall back.
7. **Do not assign vLLM + GGUF labels to Intel GPUs, or vLLM + AWQ labels
   to AMD GPUs,** at any concurrency. Both pairings contradict the
   upstream vLLM hardware table (P4).
8. **Do not claim llama.cpp loads EXL3/AWQ/FP8 safetensors directly.**
   GGUF only; other containers are conversion inputs (L7/L8).
9. **Do not claim SGLang ROCm support for consumer Radeon cards, or vLLM
   TPU quantization in released wheels.** Both are UNVERIFIED above
   (S3, V6): plausible, undocumented.

## engine_info entries that need correcting

`engine_info` is generated from `data/engines/*.json`; fixes below name the
record field to change. (This audit edits no data records — owners in §6 of
docs/37 own those files.)

1. **llama.cpp — entry is empty; this is a bug, not missing data.**
   `compatibility.json` ships `llama.cpp: {status: null, license: null,
   supported_backends: [], best_for: [], avoid_for: []}` because
   `tools/build_joined_views.py` looks up engine id `"llama.cpp"` while the
   record is `data/engines/llama-cpp.json` (id `llama-cpp`). Fix the id
   mapping, then the entry should carry: license MIT, backends
   `cuda, hip, metal, vulkan, sycl, cpu` (the record today lists
   cuda/hip/metal/vulkan/opencl/cpu-avx512/cpu-avx2/webgpu/openvino and
   omits `sycl` despite SYCL being a documented Intel-GPU backend, L4).
   Separately, the record's `supported_formats` must drop `exl2, exl3,
   safetensors` as loadable formats (L8); `nvfp4`/`mxfp4` there need
   re-verification against the GGUF type list before being re-added.
2. **vllm — remove `metal`, qualify the rest.** Backends should read CUDA,
   ROCm, XPU, TPU (separate tpu-inference project, V5/V6), CPU (x86
   AVX512-recommended/AVX2-limited, ARM, s390x — not a bare `cpu-avx512`,
   V7). `supported_formats` including `gguf` needs the caveat "CUDA/AMD
   only" (P4). `best_for` "broad quantization coverage" needs the ROCm
   qualifier from V3/V4.
3. **sglang — replace `cpu-avx512` with an Intel-AMX CPU qualifier (S6),
   qualify `rocm` as Instinct/CDNA-documented (S3) and `metal` as
   README-listed via MLX (S7).** `supported_formats` should note the
   platform splits in S8 (plain `gptq` removed on NVIDIA; NVFP4 =
   `modelopt_fp4` on NVIDIA, `petit_nvfp4` on AMD) rather than listing
   `nvfp4` flatly.
4. **exllamav3 — add `rocm` (RDNA, Linux; CDNA excluded), delete "AMD"
   from `avoid_for`, and mark `cpu-avx512`/`cpu-avx2` as MoE-offload-only
   (E2/E3/E5).** The `hardware_caveats` line "No ROCm, Metal, or Vulkan
   path documented" is likewise stale.
5. **mlx-lm — soften `avoid_for` "Non-Apple hardware, without exception"
   (M2), and widen `supported_formats` beyond 4-bit/8-bit/bf16 to the
   affine 2/3/5/6-bit and mxfp4/mxfp8/nvfp4 modes (M3).** Keep the
   multi-tenant-server warning; nothing upstream contradicts it.
6. **pick_index.py (integrator-owned) — split the quant ladder per
   engine** before any pick label is rendered as a runnable artifact:
   Apple/MLX rows need MLX quant names, AMD/Intel multi-user rows must
   not pair vLLM with AWQ/GGUF labels (P1–P4), and Intel multi-user
   answers need a different engine-route decision than the current
   vendor+concurrency rule.

## Method and limits

Primary sources only: ggml-org/llama.cpp README + `docs/build.md` + SYCL
backend doc + feature-matrix wiki; docs.vllm.ai stable quantization,
GPU/CPU install, ModelOpt and TPU-project pages; docs.sglang.io hardware
and quantization pages plus the sgl-project README; ml-explore/mlx install
docs, mlx-lm README and `mlx_lm/utils.py`; turboderp-org/exllamav3 README
and `doc/convert.md`. Where a guessed docs URL 404'd (an early
`docs.vllm.ai/.../hardware_support.html`, `docs.sglang.ai/backend/`), the
claim was re-checked at the project's actual docs index or marked
UNVERIFIED — never carried on the guess. Upstream docs move quickly
(several pages above carry 2026 release-specific caveats); re-verify
before quoting a verdict in marketing copy.
