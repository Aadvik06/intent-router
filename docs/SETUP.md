# Machine setup

Fill in exact versions once they are installed and working, and keep them here and pinned in `pyproject.toml`.

## Apple M1 MacBook Air (development, CPU benchmarks, C++ client)

- Python 3.11 (native arm64, not Rosetta). Check with `python -c "import platform; print(platform.machine())"` → `arm64`.
- Virtual environment in `.venv/` (git-ignored).
- Python packages (M1, M3, M4): `torch`, `transformers`, `datasets`, `onnx`, `onnxruntime`, `openvino`, export tool (see D-4).
- C++ (M6): Xcode command line tools (`xcode-select --install`), CMake, the prebuilt **ONNX Runtime release for macOS arm64** from GitHub releases, unpacked to a git-ignored folder (for example `third_party/onnxruntime/`).
- Docker Desktop for Mac (M7), arm64 images.

Setup commands used (in the Mac clone of the repo):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -c "import platform; print(platform.machine())"   # arm64
pip install -U pip
pip install -e ".[dev]"
```

The fine-tuned checkpoint is not in git. It is copied from the RTX 4050 laptop through a **private** Hugging Face model repo (made public only at M9):

```bash
hf auth login   # a read token is enough on the Mac; never commit tokens
hf download Aadvik06/intent-router-distilbert-banking77 --local-dir models/distilbert-banking77 \
    --exclude "onnx/*" --exclude "reference/*"
shasum -a 256 models/distilbert-banking77/model.safetensors   # 128fbff9f11b9390... (M2 results file)
pytest tests/test_reload.py   # reproduces the M2 test accuracy exactly
```

The ONNX files (M4) and the parity reference come from the same repo, made on the RTX 4050 laptop. Their folders in the repo match `models/`, so they land in `models/onnx/` and `models/reference/`:

```bash
MACOSX_DEPLOYMENT_TARGET=15.0 pip install -e ".[onnx,cpu,openvino]"
hf download Aadvik06/intent-router-distilbert-banking77 --include "onnx/*" --include "reference/*" --local-dir models
shasum -a 256 models/onnx/model.onnx models/onnx/model.int8.onnx   # compare with models/onnx/*_info.json
pytest tests/test_backend_onnxruntime.py tests/test_backend_openvino.py -s   # parity on the M1
```

Versions below are from the M3 results file `benchmarks/results/2026-12-12_0937_m1_benchmark_pytorch_fp32.json`, and for onnxruntime and openvino from the M4 results files `benchmarks/results/2026-12-15_2245_m1_benchmark_onnxruntime_fp32.json` and `benchmarks/results/2026-12-16_1041_m1_benchmark_openvino_fp32.json`. onnx and onnxscript are not recorded in results files; their versions are the installed pins.

| Tool | Version |
|---|---|
| macOS | 15.5 (arm64) |
| Python | 3.11.11 |
| torch | 2.15.0 (CPU) |
| transformers / tokenizers | 5.27.0 / 0.23.3 |
| scikit-learn / numpy | 1.9.1 / 2.4.6 |
| onnx / onnxscript | 1.23.2 / 0.7.2 (`pip install -e ".[onnx]"`) |
| onnxruntime | 1.32.0 (`pip install -e ".[onnx,cpu]"`; the Apple Silicon wheel needs macOS 14+) |
| openvino | 2026.5.1 (`pip install -e ".[onnx,cpu,openvino]"`). Default CPU inference precision on the Apple M1 is **f16**, so without the hint an "FP32" run would really be FP16; the backend forces f32 and records both (`inference_precision`, `default_inference_precision`) |
| CMake | (M6) |

## Windows laptop with RTX 4050 (training, GPU benchmarks)

- Use **WSL2 with Ubuntu** for everything (training, ONNX Runtime GPU, Docker). It avoids most Windows build and path problems and matches the Linux CI.
- Install the current NVIDIA Windows driver; inside WSL2, check `nvidia-smi` sees the RTX 4050. Do not install a Linux display driver inside WSL2.
- Python 3.11 in WSL2, `.venv/`, PyTorch built for CUDA, `onnxruntime-gpu`, TensorRT (versions must match ONNX Runtime's documented CUDA/cuDNN/TensorRT requirements; check them at install time).
- Clone the repo **inside the WSL2 filesystem** (for example `~/code/intent-router`), not under `/mnt/c/...`, for much faster file access.
- Docker Desktop with the WSL2 backend and GPU support (stretch for a CUDA image).
- Power: plugged in, best-performance mode, for any benchmark.

Setup commands used (in Ubuntu, from `~/code/intent-router`). Python 3.11 comes from [`uv`](https://docs.astral.sh/uv/), because Ubuntu 26.04 ships Python 3.14; Ubuntu's own Python is left untouched.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev,analysis]"   # on Linux, torch from PyPI includes CUDA
```

| Tool | Version |
|---|---|
| Windows 11 / WSL2 Ubuntu | Windows 11 (build 10.0.22621) / Ubuntu 26.04.1 LTS, WSL version 2 |
| NVIDIA driver | Windows driver, KMD 621.47 (`nvidia-smi` 620.85.01 inside WSL2) |
| Highest CUDA the driver supports | 13.5 |
| GPU memory | 6141 MiB total (about 570 MiB used by the Windows display at idle) |
| uv | 0.13.14 |
| Python | 3.11.18 (installed by `uv python install 3.11`) |
| torch | 2.15.0+cu132 (built for CUDA 13.2; `torch.cuda.is_available()` is True) |
| transformers / tokenizers / datasets | 5.27.0 / 0.23.3 / 5.2.0 |
| scikit-learn / numpy | 1.9.1 / 2.4.6 |
| ruff / pytest | 0.17.7 / 9.2.0 |
| huggingface_hub (`hf` CLI) | 2.7.0 (installed with transformers; the command is `hf repos create`, not `hf repo create`) |
| matplotlib | 3.11.2 |
| onnx / onnxscript | 1.23.2 / 0.7.2 (`uv pip install -e ".[onnx]"`; this venv has no `pip`) |
| onnxruntime-gpu | 1.32.0, built for CUDA 13 (`uv pip install -e ".[gpu]"`); CUDA provider loads with torch's CUDA 13.2 / cuDNN 9.26 libraries via `ort.preload_dlls()` |
| cuDNN (bundled with torch) | 9.26.0.51 (`nvidia-cudnn-cu13`); also used by onnxruntime-gpu 1.32.0 |
| openvino | 2026.5.1 (`uv pip install -e ".[openvino]"`), for the parity test only; default CPU inference precision on the i9-13900H is f32 |
| M1 tests on Linux | 8 passed; ruff clean |
| TensorRT | 10.16.1.11 (`tensorrt-cu13`, in the `gpu` extra). 10.x because ONNX Runtime 1.32 links `libnvinfer.so.10`. The backend imports `tensorrt_libs` to load it; without that ONNX Runtime falls back to CUDA |

### Windows native (M1 data work only, until WSL2 is installed)

M1 was run in a native Windows `.venv` (WSL2 not installed yet). This environment uses CPU-only torch and is **not** used for training or GPU benchmarks; those happen in WSL2 from M2.

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"
```

| Tool | Version |
|---|---|
| Windows | 11 (build 10.0.22621) |
| Python | 3.11.9 |
| torch | 2.15.0+cpu |
| transformers | 5.27.0 |
| tokenizers | 0.23.3 |
| datasets | 5.2.0 |
| scikit-learn | 1.9.1 |
| ruff | 0.17.7 |
| pytest | 9.2.0 |

## Google Colab (backup for training only)

Not used so far: M2 trained on the RTX 4050. If it is ever used, `src/intent_router/results.py` first needs a `colab` machine tag.

- Use the same `training/train.py` and the same seed. Record the GPU type in the metrics JSON.

## Secrets

- If a Hugging Face token is needed (for uploading the model), put it in an environment variable or a git-ignored `.env`. Never commit it.
