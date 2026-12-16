"""Check owned documentation links and the single active documentation entry tree."""
from pathlib import Path
import re,json,urllib.parse
ROOT=Path(__file__).resolve().parents[2]
files=[ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'STATUS.md']
for folder in ['docs','reports','milestones']:files.extend((ROOT/folder).rglob('*.md'))
broken=[];checked=0
for p in files:
 text=p.read_text();text=re.sub(r'```.*?```','',text,flags=re.S)
 for m in re.finditer(r'!?\[[^\]]*\]\(([^\s)]+)\)',text):
  value=m.group(1).strip('<>')
  if re.match(r'^[a-zA-Z][\w+.-]*:|^#',value):continue
  value=urllib.parse.unquote(value.split('#')[0])
  target=(p.parent/value).resolve() if not value.startswith('/') else Path(value)
  checked+=1
  if not target.exists():broken.append({'file':str(p.relative_to(ROOT)),'link':value})
active=[ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'STATUS.md',*list((ROOT/'docs/design').rglob('*.md'))]
conflicts=[]
for p in active:
 s=p.read_text()
 if re.search(r'^>.*最新覆盖',s,re.M):conflicts.append(str(p.relative_to(ROOT))+': stacked override')
 if p!=ROOT/'STATUS.md' and p.name=='STATUS.md':conflicts.append(str(p.relative_to(ROOT))+': duplicate status')
 if '300,000,000,000' in s or '3600秒' in s or '300GB' in s:conflicts.append(str(p.relative_to(ROOT))+': duplicated resource limit')
assert not (ROOT/'docs/CODEX_HANDOFF.md').exists()
assert len(list((ROOT/'docs/design').rglob('STATUS.md')))==0
result={'status':'PASS' if not broken and not conflicts else 'FAIL','markdown_files':len(files),'local_links_checked':checked,'broken_links':broken,'active_conflicts':conflicts,'active_files':[str(p.relative_to(ROOT)) for p in active]}
(ROOT/'reports/documentation/check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False));raise SystemExit(bool(broken or conflicts))
