# Use a fresh CPython environment, copying the CUDA stack without hard links.
set -euo pipefail
source work/scripts/dr_env.sh
if [[ ! -e .conda/envs/driverender ]]; then
  .conda/envs/g3_train/bin/python -m venv --copies .conda/envs/driverender
fi
dest=.conda/envs/driverender/lib/python3.12/site-packages
test ! -e "$dest/torch"
(
 cd .conda/envs/g3_train/lib/python3.12/site-packages
 cp -a --reflink=auto torch torch-*.dist-info torchvision* torchgen functorch triton* cuda cuda_* nvidia nvidia_* \
    numpy numpy.libs numpy-*.dist-info scipy scipy.libs scipy-*.dist-info cv2 opencv_python* PIL pillow* \
    sympy* mpmath* networkx* jinja2* markupsafe* fsspec* filelock* typing_extensions* \
    "$RV_ROOT/$dest/"
)
python -m pip install --retries 2 --timeout 90 'setuptools<82' 'einops>=0.8,<0.9' 'ftfy>=6.2,<7' 'regex>=2024.11' 'safetensors>=0.5,<1' transformers==4.57.6 'sentencepiece>=0.2,<0.3' 'protobuf>=4.25,<8' 'imageio>=2.34,<3' 'imageio-ffmpeg>=0.5,<0.7' PyYAML==6.0.5 'tqdm>=4.66,<5' huggingface-hub==0.36.2
python -m pip check
