#!/usr/bin/env python3
"""M4 v4: exactly three predeclared paired full repetitions, no result selection."""
import argparse,json,subprocess,statistics,csv,hashlib
from pathlib import Path
from validate_milestone3 import ROOT
from validate_milestone4 import SCENES

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,default=ROOT/'results/milestone4_v4')
 p.add_argument('--evaluate-only',action='store_true')
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 for repeat in range(1,4):
  target=a.output/f'repeat_{repeat}'
  if not a.evaluate_only:
   # Balance execution order without changing any settings or selecting a result.
   order=['0','1'] if repeat!=2 else ['1','0']
   subprocess.run(['python3',str(ROOT/'scripts/validate_milestone4.py'),'--output',str(target),
                   '--switches',*order],cwd=ROOT,check=True)
  subprocess.run(['/home/aaa/.venvs/orbslam-evo/bin/python',str(ROOT/'scripts/audit_milestone4.py'),
                  '--root',str(target)],stdout=(a.output/f'audit_repeat_{repeat}.log').open('w'),check=True)
 aggregate={'repetitions':3,'order':{'1':['off','on'],'2':['on','off'],'3':['off','on']},'scenes':{}}
 limits={'walking_xyz':.018,'bonn_balloon':.032,'bonn_crowd':.030,'walking_halfsphere':.045}
 for scene in SCENES:
  values={};records=[]
  for repeat in range(1,4):
   d=a.output/f'repeat_{repeat}';v=json.loads((d/'validation.json').read_text());audit=json.loads((d/'audit.json').read_text())
   record={'repeat':repeat,'comparison':v['comparisons'][scene]}
   for switch in ['off','on']:
    key=scene+'_'+switch;record[switch]=v['runs'][key];record[switch]['audit']=audit['runs'][key]
   records.append(record)
  for switch in ['off','on']:
   values[switch]={'ate_each':[r[switch]['ate']['rmse'] for r in records],
       'median_ate':statistics.median(r[switch]['ate']['rmse'] for r in records),
       'state3_each':[r[switch]['tracking_states'].get('3',0) for r in records],
       'state3_events_each':[r[switch]['audit']['state_episodes']['3'] for r in records],
       'new_maps_each':[r[switch]['audit']['new_maps_after_initialization'] for r in records],
       'active_resets_each':[r[switch]['audit']['active_map_reset_log_events'] for r in records],
       'amortized_ms_each':[r[switch]['compensation']['all_mean']['compensation_ms'] for r in records]}
  off,on=values['off']['median_ate'],values['on']['median_ate']
  values['checks']={'absolute_limit':limits[scene],'absolute_ate_pass':on<limits[scene],
     'within_5_percent_off':on<=1.05*off,
     'no_added_maps_each_pair':all(r['on']['audit']['new_maps_after_initialization']<=r['off']['audit']['new_maps_after_initialization'] for r in records),
     'no_on_new_maps':all(r['on']['audit']['new_maps_after_initialization']==0 for r in records),
     'no_added_state3_each_pair':all(r['on']['tracking_states'].get('3',0)<=r['off']['tracking_states'].get('3',0) for r in records)}
  values['records']=records;aggregate['scenes'][scene]=values
 aggregate['performance_pass']=all(s['checks']['absolute_ate_pass'] and s['checks']['within_5_percent_off'] and
      s['checks']['no_added_maps_each_pair'] and s['checks']['no_on_new_maps'] and (name!='walking_xyz' or s['checks']['no_added_state3_each_pair'])
      for name,s in aggregate['scenes'].items())
 prior=json.loads((a.output/'prior_artifacts_sha256.json').read_text())
 assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in prior.items())
 aggregate['prior_files_preserved']=len(prior)
 (a.output/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
 print(json.dumps({name:{'off':s['off']['median_ate'],'on':s['on']['median_ate'],'checks':s['checks']} for name,s in aggregate['scenes'].items()},indent=2),flush=True)
if __name__=='__main__':main()
