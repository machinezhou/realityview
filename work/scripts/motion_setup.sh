# Run as a bounded setup job. Keep the public generators and existing venv intact.
set -euo pipefail
source work/scripts/dr_env.sh
export HOME="$RV_ROOT/.cache/motion" XDG_CACHE_HOME="$RV_ROOT/.cache/motion/cache"
export MPLCONFIGDIR="$HOME/mpl" HF_HOME="$HOME/hf"
mkdir -p "$MPLCONFIGDIR"
python - <<'PY'
import json,subprocess
if int(subprocess.check_output(['du','-sB1','.']).split()[0])+24000000000 >= json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
    raise SystemExit('Insufficient project budget')
PY
dst="$RV_ROOT/.conda/envs/gmos"
test ! -e "$dst"
.conda/envs/g3_train/bin/python -m venv --copies "$dst"
export PATH="$dst/bin:$PATH"
(
  cd .conda/envs/driverender/lib/python3.12/site-packages
  cp -a --reflink=auto torch torch-* torchvision* torchgen functorch triton* cuda cuda_* nvidia nvidia_* \
      PIL pillow* sympy* mpmath* networkx* jinja2* markupsafe* fsspec* filelock* typing_extensions* \
      einops* huggingface_hub* hf_xet* yaml _yaml pyyaml* requests* idna* urllib3* charset_normalizer* certifi* \
      safetensors* tqdm* packaging* setuptools* "$dst/lib/python3.12/site-packages/"
)
python -m pip install --retries 3 --timeout 90 'numpy==1.26.4' opencv-python-headless==4.11.0.86 \
    scipy==1.15.3 'hydra-core>=1.3,<1.4' 'iopath==0.1.10' mediapy==1.2.7 'pandas>=2.2,<3' 'matplotlib<3.11'
python -m pip check
python -m pip freeze > "$HOME/freeze.txt"
python upstream/gmos/inference_gmos_s.py --help
