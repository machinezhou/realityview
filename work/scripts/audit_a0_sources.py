"""Static preflight against pinned source snapshots; no upstream code execution."""
from pathlib import Path
import argparse
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
sources = ROOT / 'upstream/a0-source-audit'
pins = {'drivestudio': ('ziyc/drivestudio', 'e59bda4fa681f829dbb1d65f0de582b0f633c450'),
        'dggt': ('xiaomi-research/dggt', 'a3276d2bbe4cbb03bcc117830b1836110a27adeb')}
manifest = []
for path in sorted(sources.rglob('*')):
    if path.is_file():
        repo_name = path.relative_to(sources).parts[0]
        repo, sha = pins[repo_name]
        relative = path.relative_to(sources / repo_name).as_posix()
        manifest.append({'repository': repo, 'commit': sha, 'path': relative,
            'url': f'https://github.com/{repo}/blob/{sha}/{relative}',
            'snapshot_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
path = sources / 'dggt/inference.py'
tree = ast.parse(path.read_text())
flags = []
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        flags.extend(arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
destinations = sorted({flag.lstrip('-').replace('-', '_') for flag in flags})
used = sorted({node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'args'})
missing = sorted(set(used) - set(destinations))
parser = argparse.ArgumentParser()
parser.add_argument('-diffusion', action='store_true')
namespace = parser.parse_args([])
try:
    namespace.difix
except AttributeError as exc:
    namespace_check = str(exc)
out = ROOT / 'reports/demo_teacher/a0'
out.mkdir(parents=True, exist_ok=True)
(out / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
result = {'method': 'AST only; minimal local argparse demonstration; no model/GPU inference',
    'declared_destinations': destinations, 'used_args_attributes': used,
    'undeclared_attributes': missing, 'namespace_check': namespace_check,
    'model_execution': 'NOT_RUN'}
(out / 'dggt_static_checks.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
