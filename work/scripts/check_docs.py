"""Check owned documentation links and the single active documentation entry tree."""
from pathlib import Path
import argparse,json,re,urllib.parse
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check-only',action='store_true',help='Leave the saved check report unchanged')
args=parser.parse_args()
files=[ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'STATUS.md']
for folder in ['docs','reports','milestones']:files.extend((ROOT/folder).rglob('*.md'))
broken=[];checked=0
links={p:set() for p in files}
for p in files:
 text=p.read_text();text=re.sub(r'```.*?```','',text,flags=re.S)
 for m in re.finditer(r'!?\[[^\]]*\]\(([^\s)]+)\)',text):
  value=m.group(1).strip('<>')
  if re.match(r'^[a-zA-Z][\w+.-]*:|^#',value):continue
  value=urllib.parse.unquote(value.split('#')[0])
  target=(p.parent/value).resolve() if not value.startswith('/') else Path(value)
  links[p].add(target)
  checked+=1
  if not target.exists():broken.append({'file':str(p.relative_to(ROOT)),'link':value})
active=[ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'STATUS.md',*list((ROOT/'docs/design').rglob('*.md'))]
conflicts=[]
for p in active:
    s=p.read_text()
    if re.search(r'^>.*最新覆盖',s,re.M):conflicts.append(str(p.relative_to(ROOT))+': stacked override')
    if p!=ROOT/'STATUS.md' and p.name=='STATUS.md':conflicts.append(str(p.relative_to(ROOT))+': duplicate status')
    if '300,000,000,000' in s or '3600秒' in s or '300GB' in s:conflicts.append(str(p.relative_to(ROOT))+': duplicated resource limit')
    if re.search(r'禁止显式几何|不引入显式几何|当前采用生成优先|从六路同步|当前.*六路扩展训练',s):
        conflicts.append(str(p.relative_to(ROOT))+': obsolete active architecture')
    for rel in re.findall(r'\]\(([^)#\s]+)',s):
        if '://' in rel:
            continue
        dest=(p.parent / rel).resolve()
        if dest.is_relative_to(ROOT/'docs/archive') and dest != ROOT/'docs/archive/README.md':
            conflicts.append(str(p.relative_to(ROOT))+': active link to retired instructions')
for p in (ROOT/'docs/archive/2026-12-19').rglob('*.md'):
    if '非执行' not in p.read_text().splitlines()[0]:
        conflicts.append(str(p.relative_to(ROOT))+': missing archive marker')
assert not (ROOT/'docs/CODEX_HANDOFF.md').exists()
assert len(list((ROOT/'docs/design').rglob('STATUS.md')))==0
leaves=set((ROOT/'docs/design').rglob('*.md'))
entry=ROOT/'docs/design/README.md'
reports=ROOT/'reports/README.md'
for index in (entry,reports):
    if index not in links[ROOT/'README.md']:
        conflicts.append(str(index.relative_to(ROOT))+': missing from project homepage')
for p in sorted((ROOT/'reports/white').rglob('*.md')):
    if p not in links.get(reports,set()):
        conflicts.append(str(p.relative_to(ROOT))+': missing from report index')
visited=set()
def visit(page):
    if page in visited:
        return
    visited.add(page)
    for next_page in links.get(page,set()) & leaves:
        visit(next_page)
visit(entry)
for p in leaves-visited:
    conflicts.append(str(p.relative_to(ROOT))+': detached from design index')
result={'status':'PASS' if not broken and not conflicts else 'FAIL','markdown_files':len(files),'local_links_checked':checked,'broken_links':broken,'active_conflicts':conflicts,'active_files':[str(p.relative_to(ROOT)) for p in active]}
if not args.check_only:
    (ROOT/'reports/documentation/check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False));raise SystemExit(bool(broken or conflicts))
