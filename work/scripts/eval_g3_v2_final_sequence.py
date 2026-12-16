"""Final-step control: evaluate trained adapters even when selection retained step zero."""
from pathlib import Path
import subprocess,json,sys,os,torch,shutil
R=Path(__file__).resolve().parents[2];os.chdir(R);status=R/'runs/g3_v2_final_sequence.json';assert not status.exists()
for arm in ['six','single','three','crossview']:
 status.write_text(json.dumps({'stage':'RUNNING','arm':arm})+'\n')
 if arm=='single':
  root=R/'runs/g3_v2_single';best=torch.load(root/'adapter.pt',map_location='cpu',weights_only=True);last=torch.load(root/'last_adapter.pt',map_location='cpu',weights_only=True)
  assert best.keys()==last.keys() and all(torch.equal(best[k],last[k]) for k in best)
  (R/'reports/g3_controlled_v2/single_final_equivalence.json').write_text(json.dumps({'status':'PASS','reason':'Selected step equals final 1800; every saved adapter tensor identical','reuse':'runs/g3_v2_single_eval'},indent=2)+'\n');del best,last
  continue
 code=subprocess.call([sys.executable,'work/scripts/bounded_run.py','--name','g3_v2_'+arm+'_last_eval_monitor','--',sys.executable,'work/scripts/eval_g3_controlled_v2.py','--arm',arm,'--checkpoint','last'])
 if code:status.write_text(json.dumps({'stage':'FAIL','arm':arm,'exit_code':code})+'\n');raise SystemExit(code)
status.write_text(json.dumps({'stage':'COMPLETE'})+'\n')
