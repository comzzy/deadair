# Running DeadAir on Vast

Use a PyTorch image, not a Jupyter-only template. This box has no GPU; training and the full test run need CUDA.

## Instance

1. On https://cloud.vast.ai/templates/ pick a current **PyTorch** template (CUDA 12.x, Ubuntu).
2. Search for a single GPU:
   - Prefer an **RTX 3090 12–24 GB** around $0.19/hr if the host looks reliable.
   - An **RTX 3060 12 GB** around $0.07/hr is enough for `tiny.en` / `base.en` and the guard. Skip it if you also want `small.en` and the host is flaky.
3. Disk: **80 GB** so LibriSpeech, MUSAN music+noise, feature cache, and the tarballs all fit. You can delete the `.tar.gz` files after extract if you need room.
4. On-demand, not interruptible. A preemption mid-eval wastes the hour.
5. SSH in (or use Vast's browser terminal). Install `git`, `ffmpeg`, `python3-venv`, and `wget` if they are missing.

## Get the code and data

Copy the repo onto the instance. If you scp from this machine:

```bash
# from the machine that has the repo
rsync -a --exclude .venv --exclude data/features --exclude checkpoints/smoke.pt \
  /workspace/deadair/ root@VAST_IP:/workspace/deadair/
```

If the raw tarballs are already under `data/raw/`, take them too; it saves a long download. Otherwise the prepare step will look for:

- `data/raw/librispeech/{test-clean,dev-clean,train-clean-100}.tar.gz`
- `data/raw/musan/musan.tar.gz`
- `data/raw/keyboard/unicae_games_keyboard_soundpack_1.zip`

and extract them. To fetch them on the instance:

```bash
cd /workspace/deadair
mkdir -p data/raw/librispeech data/raw/musan data/raw/keyboard
wget -c -O data/raw/librispeech/test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
wget -c -O data/raw/librispeech/dev-clean.tar.gz https://www.openslr.org/resources/12/dev-clean.tar.gz
wget -c -O data/raw/librispeech/train-clean-100.tar.gz https://www.openslr.org/resources/12/train-clean-100.tar.gz
wget -c -O data/raw/musan/musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
wget -c -O data/raw/keyboard/unicae_games_keyboard_soundpack_1.zip \
  https://opengameart.org/sites/default/files/unicae_games_keyboard_soundpack_1.zip
```

## Python

```bash
cd /workspace/deadair
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -r requirements.txt
# If the template has no CUDA torch, install the one it documents, then rerun pip.
# torchaudio is not in requirements.txt; install a wheel that matches the image's CUDA torch.
pip install torchaudio
# faster-whisper (CTranslate2) still needs CUDA 12 cublas even on a CUDA 13 image:
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
. scripts/ct2_cuda_env.sh
python -c "import torch; assert torch.cuda.is_available(), torch.__version__"
export PYTHONPATH=/workspace/deadair
```

## Run

Two hours is enough for prepare, feature extract, training, and a full `tiny.en` eval of all four systems. Add a third hour if you also want `base.en`:

```bash
export DEADAIR_TIME_BUDGET=9000    # 2.5 hours; raise to 12000 for tiny.en,base.en
export DEADAIR_DEVICE=cuda
export DEADAIR_ASR_MODELS=tiny.en  # or tiny.en,base.en
./scripts/run_vast.sh
```

On a CUDA 13 PyTorch image, source `scripts/ct2_cuda_env.sh` in the same shell (or eval will fail with a missing `libcublas.so.12`). The script stops cleanly when the budget runs out. Checkpoints land in `checkpoints/deadair.pt`. Eval CSVs under `results/` are append-safe (`--resume`). If you have to restart, run the same command; already-scored clips are skipped.

Watch GPU memory and logs in `results/train_log.jsonl` and the CSVs. Do not leave the instance idle after the run.

## Copy results back, then destroy

```bash
# on your machine
rsync -a root@VAST_IP:/workspace/deadair/results/ ./results/
rsync -a root@VAST_IP:/workspace/deadair/checkpoints/deadair.pt ./checkpoints/
rsync -a root@VAST_IP:/workspace/deadair/manifests/ ./manifests/
```

Then stop and destroy the instance in the Vast UI so disk stops billing. Confirm the instance is gone before you walk away.

If prepare was interrupted mid-extract, delete the partial `data/raw/musan/musan` or `data/raw/librispeech/LibriSpeech/train-clean-100` directory and extract again.
