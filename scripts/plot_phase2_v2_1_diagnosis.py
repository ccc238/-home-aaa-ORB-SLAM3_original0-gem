#!/usr/bin/env python3
"""Same-input visual evidence, with historical versus current provenance explicit."""
from pathlib import Path
import csv,json
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1];out=root/'results/phase2_ablation_v2_1';plots=out/'plots';plots.mkdir(exist_ok=True)
old=root/'results/phase2_ablation_v2/runs/tum_walking_halfsphere/Full_Phase2/repeat_1';new=out/'runs/tum_walking_halfsphere/Full_Phase2/repeat_1'
rows=[]
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,d,label in zip(axes,[old,new],['Scheme A v2 Full, trial 1','v2.1 Full, trial 1']):
 f=next(r for r in csv.DictReader((d/'frames.csv').open()) if r['input_id']=='396');rows.append({'label':label,**f});
 if (d/'dynamic_396.png').exists():
  picture=plt.imread(d/'dynamic_396.png');rows[-1]['visual_source']='native debug PNG'
 else:
  # The native logger saves peaks/50-frame intervals, not this cleared frame.
  # A logged ZERO final area uniquely specifies the all-zero mask; do not invent points.
  assert float(f['occlusion_ratio'])==0 and int(f['unknown_pixels'])==0
  lines=[x.split() for x in (out/'associations/tum_walking_halfsphere.txt').read_text().splitlines() if x.strip() and not x.startswith('#')]
  entry=next(e for e in json.loads((out/'inventory.json').read_text()) if e['name']=='tum_walking_halfsphere')
  assert abs(float(lines[396][0])-float(f['timestamp']))<1e-6
  picture=np.asarray(Image.open(Path(entry['sequence'])/lines[396][1]).convert('RGB'))
  rows[-1]['visual_source']='raw RGB with logged all-zero final mask; no feature coordinates invented'
  label+=f'\nzero final mask; inliers={f["static_inliers"]}; state={f["tracking_state"]}; guard={f["unknown_mask_guard_triggered"]}\nRaw RGB (feature coordinates not recorded)'
 ax.imshow(picture);ax.set_title(label,fontsize=9);ax.axis('off')
assert rows[0]['timestamp']==rows[1]['timestamp']
fig.suptitle('walking_halfsphere, same input frame 396: desk/chair mask comparison')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(plots/('halfsphere_frame396_comparison.'+ext),dpi=240,bbox_inches='tight')
plt.close(fig)
r=list(csv.DictReader((new/'frames.csv').open()));r=[x for x in r if 370<=int(x['input_id'])<=420];ids=[int(x['input_id']) for x in r]
fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
ax[0].plot(ids,[float(x['reference_rotation_deg']) for x in r],label='Selected reference rotation (deg)');ax[0].axhline(3.5,color='gray',ls='--',label='Reference limit 3.5 deg');ax[0].set_ylabel('deg');ax[0].legend(fontsize=8)
ax[1].plot(ids,[float(x['pnp_inlier_ratio']) for x in r],label='PnP inlier ratio');ax[1].axhline(.5,color='gray',ls='--',label='Growth threshold 0.50');ax[1].axhline(.6,color='black',ls=':',label='Recovery threshold 0.60');ax[1].legend(fontsize=8)
ax[2].plot(ids,[int(x['unknown_pixels']) for x in r],label='Unknown mask pixels');ax[2].plot(ids,[int(x['unknown_pixels_before_guard']) for x in r],label='Before sanity guard',alpha=.6);ax[2].plot(ids,[int(x['growth_pixels']) for x in r],label='Growth pixels');ax[2].set_ylabel('pixels');ax[2].set_xlabel('Input frame');ax[2].legend(fontsize=8)
for a in ax:a.axvline(396,color='red',alpha=.5);a.grid(alpha=.2)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(plots/('halfsphere_frame396_gates.'+ext),dpi=240,bbox_inches='tight')
(out/'halfsphere_frame396_comparison.json').write_text(json.dumps(rows,indent=2))
# Fixed same-input historical M3 comparisons, explicitly not missing M5 controls.
paired=[]
for scene,old_name,frame in [('bonn_balloon','bonn_balloon',200),('bonn_moving_nonobstructing_box','bonn_box',350)]:
 before=root/'results/phase2_ablation_v2/runs'/scene/'Full_Phase2/repeat_1'
 after=out/'runs'/scene/'Full_Phase2/repeat_1'
 if not (after/f'dynamic_{frame}.png').exists():continue
 pair=[];fig,axes=plt.subplots(1,2,figsize=(13,5))
 for axis,d,label in zip(axes,[before,after],['Scheme A v2 Full, trial 1','v2.1 Full, trial 1']):
  record=next(x for x in csv.DictReader((d/'frames.csv').open()) if int(x['input_id'])==frame)
  pair.append({'label':label,'directory':str(d),**record})
  axis.imshow(plt.imread(d/f'dynamic_{frame}.png'));axis.set_title(label);axis.axis('off')
 assert pair[0]['timestamp']==pair[1]['timestamp']
 fig.suptitle(f'{scene}, identical input {frame}; v2 versus v2.1, same timestamp, trial 1')
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(plots/f'{scene}_frame{frame}_comparison.{ext}',dpi=240,bbox_inches='tight')
 plt.close(fig);paired.append({'scene':scene,'frame':frame,'records':pair})
(out/'bonn_same_frame_comparisons.json').write_text(json.dumps(paired,indent=2))
