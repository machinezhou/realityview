"""Add the linker name omitted from NVIDIA's runtime wheel, inside this project only."""
from pathlib import Path
root=Path(__file__).resolve().parents[2]
lib=root/'.conda/envs/realityview/lib/python3.12/site-packages/nvidia/cu13/lib'
assert (lib/'libcudart.so.13').is_file()
link=lib/'libcudart.so'
if not link.exists(): link.symlink_to('libcudart.so.13')
