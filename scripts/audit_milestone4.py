#!/usr/bin/env python3
"""Audit M4 masks, state episodes, timestamps and common-time fixed-scale ATE."""
import argparse
import csv,json,math,hashlib,subprocess,zipfile,re
from pathlib import Path
import numpy as np
from PIL import Image
project=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=project/'results/milestone4_v4')
p.add_argument('--datasets',type=Path,default=Path('/home/aaa/Datasets'))
p.add_argument('--evo',type=Path,default=Path('/home/aaa/.venvs/orbslam-evo/bin/evo_ape'))
args=p.parse_args();root=args.root
scenes=['bonn_balloon','walking_xyz','bonn_crowd','walking_halfsphere']
audit={'runs':{},'common_timestamps':{}}
for scene in scenes:
 off_settings=(root/(scene+'_off')/'settings.yaml').read_text()
 on_settings=(root/(scene+'_on')/'settings.yaml').read_text()
 assert off_settings.replace('Dynamic.EnableOcclusionComp: 0','Dynamic.EnableOcclusionComp: 1')==on_settings
 for switch in ['off','on']:
  name=scene+'_'+switch;d=root/name
  rows=list(csv.DictReader((d/'frames.csv').open()))
  assert [int(r['input_id']) for r in rows]==list(range(len(rows)))
  episodes={str(state):sum(r['tracking_state']==str(state) and (i==0 or rows[i-1]['tracking_state']!=str(state)) for i,r in enumerate(rows)) for state in [3,4]}
  for r in rows:
   ratio=round(float(r['occlusion_ratio'])*640*480)/(640*480)
   assert int(r['compensation_ini'])==max(12,math.floor(20*(1-ratio)))
   assert int(r['compensation_min'])==max(7,math.floor(7*(1-ratio)))
   assert int(r['static_after'])<=max(380,int(r['static_before']))
   assert int(r['compensation_budget'])==max(0,380-int(r['static_before']))
   assert int(r['compensation_margin'])==14
   assert float(r['compensation_weight'])==.5
  count=0;tracked=0;min_margin=float("inf");depth_checked=0
  for p in d.glob('features_*.csv'):
   idx=p.stem.split('_')[-1];mask=np.asarray(Image.open(d/f'final_mask_{idx}.png'))
   # Check original-scale safety distance and raw registered 5x5 depths.
   from scipy.ndimage import distance_transform_edt
   distance=distance_transform_edt(mask==0)
   dataset=args.datasets/('BONN' if scene.startswith('bonn') else 'TUM')/({'bonn_balloon':'rgbd_bonn_balloon','bonn_crowd':'rgbd_bonn_crowd','walking_xyz':'rgbd_dataset_freiburg3_walking_xyz','walking_halfsphere':'rgbd_dataset_freiburg3_walking_halfsphere'}[scene])
   association=dataset/('associations.txt' if scene.startswith('bonn') else 'associate.txt')
   if not association.exists():association=root/(scene+'_associations.txt')
   pairs=[line.split() for line in association.read_text().splitlines() if line.strip() and not line.startswith('#')]
   depth=np.asarray(Image.open(dataset/pairs[int(idx)][3]),dtype=np.float32)/5000.
   for r in csv.DictReader(p.open()):
    if r['compensated']=='1':
     x=round(float(r['raw_u']));y=round(float(r['raw_v']))
     assert r['dynamic']=='0' and mask[y,x]==0,(name,idx,r)
     assert .2<=float(r['depth_m'])<=6 and float(r['pose_info_weight'])==.5,(name,idx,r)
     assert int(r['index'])>=int(rows[int(idx)]['original_features'])
     min_margin=min(min_margin,float(distance[y,x]))
     assert distance[y,x]>=13.5,(name,idx,"margin14",r)
     x0=int(float(r['raw_u']));y0=int(float(r['raw_v']))
     patch=depth[y0-2:y0+3,x0-2:x0+3];valid=patch[np.isfinite(patch)&(patch>=.2)&(patch<=6)]
     assert len(valid)>=20 and float(valid.max()-valid.min())<=.15001,(name,idx,"depth continuity",r)
     depth_checked+=1;count+=1;tracked+=int(r['has_mappoint'])
  audit['runs'][name]={'minimum_saved_compensation_distance_to_dynamic_px':min_margin if count else None,'depth_patches_checked':depth_checked,'frames':len(rows),'state_episodes':episodes,'saved_added_point_observations_checked':count,'saved_added_observations_with_mappoint':tracked}
 off={line.split()[0]:line for line in (root/(scene+'_off')/'CameraTrajectory.txt').read_text().splitlines() if line.strip() and not line.startswith('#')}
 on={line.split()[0]:line for line in (root/(scene+'_on')/'CameraTrajectory.txt').read_text().splitlines() if line.strip() and not line.startswith('#')}
 common=sorted(off.keys()&on.keys(),key=float)
 common_dir=root/(scene+'_common');common_dir.mkdir(exist_ok=True)
 gt=args.datasets/('BONN' if scene.startswith('bonn') else 'TUM')/({'bonn_balloon':'rgbd_bonn_balloon','bonn_crowd':'rgbd_bonn_crowd','walking_xyz':'rgbd_dataset_freiburg3_walking_xyz','walking_halfsphere':'rgbd_dataset_freiburg3_walking_halfsphere'}[scene])/'groundtruth.txt'
 values={}
 for switch,trajectory in [('off',off),('on',on)]:
  path=common_dir/(switch+'.tum');path.write_text('\n'.join(trajectory[t] for t in common)+'\n')
  output=common_dir/(switch+'.zip');output.unlink(missing_ok=True)
  with (common_dir/(switch+'.log')).open('w') as log:
   subprocess.run([str(args.evo),'tum',str(gt),str(path),'--align','--t_max_diff','0.02','--save_results',str(output),'--no_warnings'],stdout=log,stderr=subprocess.STDOUT,check=True)
  with zipfile.ZipFile(output) as archive:values[switch]=json.loads(archive.read('stats.json'))['rmse']
 for switch,trajectory in [('off',off),('on',on)]:
  data=audit['runs'][scene+'_'+switch]
  lines=[line for line in (root/(scene+'_'+switch)/'CameraTrajectory.txt').read_text().splitlines() if line.strip() and not line.startswith('#')]
  log=(root/(scene+'_'+switch)/'run.log').read_text()
  data['trajectory_rows']=len(lines);data['unique_trajectory_timestamps']=len(trajectory)
  data['new_maps_after_initialization']=max(0,len(re.findall(r'Creation of new map with id:',log))-1)
  data['active_map_reset_log_events']=len(re.findall(r'LM: Active map reset recieved',log))
 audit['common_timestamps'][scene]={'poses':len(common),'off_rmse':values['off'],'on_rmse':values['on']}
manifest=json.loads((root/'input_sha256.json').read_text())
assert all(hashlib.sha256((project/f).read_bytes()).hexdigest()==h for f,h in manifest.items())
audit['source_and_authority_hashes_unchanged']=True
preservation=root/'prior_artifacts_sha256.json'
if preservation.exists():
 prior=json.loads(preservation.read_text())
 assert all(hashlib.sha256((project/f).read_bytes()).hexdigest()==h for f,h in prior.items())
 audit['prior_m4_evidence_files_preserved']=len(prior)
audit['paired_yaml_only_compensation_switch_differs']=True
(root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
