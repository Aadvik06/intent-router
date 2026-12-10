# Machine setup

Fill in exact versions once they are installed and working, and keep them here and pinned in `pyproject.toml`.

## Apple M1 MacBook Air (development, CPU benchmarks, C++ client)

- Python 3.11 (native arm64, not Rosetta). Check with `python -c "import platform; print(platform.machine())"` → `arm64`.
- Virtual environment in `.venv/` (git-ignored).
- Python packages (M1, M3, M4): `torch`, `transformers`, `datasets`, `onnx`, `onnxruntime`, `openvino`, export tool (see D-4).
- C++ (M6): Xcode command line tools (`xcode-select --install`), CMake, the prebuilt **ONNX Runtime release for macOS arm64** from GitHub releases, unpacked to a git-ignored folder (for example `third_party/onnxruntime/`).
- Docker Desktop for Mac (M7), arm64 images.

| Tool | Version |
|---|---|
| macOS | |
| Python | |
| torch | |
| transformers | |
| onnxruntime | |
| openvino | |
| CMake | |

## Windows laptop with RTX 4050 (training, GPU benchmarks)

- Use **WSL2 with Ubuntu** for everything (training, ONNX Runtime GPU, Docker). It avoids most Windows build and path problems and matches the Linux CI.
- Install the current NVIDIA Windows driver; inside WSL2, check `nvidia-smi` sees the RTX 4050. Do not install a Linux display driver inside WSL2.
- Python 3.11 in WSL2, `.venv/`, PyTorch built for CUDA, `onnxruntime-gpu`, TensorRT (versions must match ONNX Runtime's documented CUDA/cuDNN/TensorRT requirements; check them at install time).
- Clone the repo **inside the WSL2 filesystem** (for example `~/code/intent-router`), not under `/mnt/c/...`, for much faster file access.
- Docker Desktop with the WSL2 backend and GPU support (stretch for a CUDA image).
- Power: plugged in, best-performance mode, for any benchmark.

| Tool | Version |
|---|---|
| Windows / WSL2 Ubuntu | |
| NVIDIA driver | |
| CUDA (as used by torch / onnxruntime-gpu) | |
| cuDNN | |
| TensorRT | |
| torch | |
| onnxruntime-gpu | |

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

- Use the same `training/train.py` and the same seed. Record the GPU type in the metrics JSON.

## Secrets

- If a Hugging Face token is needed (for uploading the model), put it in an environment variable or a git-ignored `.env`. Never commit it.
