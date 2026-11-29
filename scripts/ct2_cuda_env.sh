# CTranslate2 (faster-whisper) wheels need CUDA 12 cublas; this image is CUDA 13.
# pip nvidia-*-cu12 packages are already installed in the project venv.
_VENV_SITE="/workspace/deadair/.venv/lib/python3.12/site-packages"
for _d in "$_VENV_SITE"/nvidia/cublas/lib "$_VENV_SITE"/nvidia/cudnn/lib \
          "$_VENV_SITE"/nvidia/cuda_runtime/lib "$_VENV_SITE"/nvidia/cuda_nvrtc/lib; do
  if [ -d "$_d" ]; then
    LD_LIBRARY_PATH="${_d}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
export LD_LIBRARY_PATH
unset _d _VENV_SITE
