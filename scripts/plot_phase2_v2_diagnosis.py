#!/usr/bin/env python3
"""Same-input visual evidence, with historical versus current provenance explicit."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1];out=root/'results/phase2_ablation_v2';plots=out/'plots';plots.mkdir(exist_ok=True)
old=root/'results/phase2_ablation/runs/tum_walking_halfsphere/Full_Phase2/repeat_1';new=out/'runs/tum_walking_halfsphere/Full_Phase2/repeat_1'
rows=[]
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,d,label in zip(axes,[old,new],['M5 Full, trial 1','Scheme A Full, trial 1']):
 f=next(r for r in csv.DictReader((d/'frames.csv').open()) if r['input_id']=='396');rows.append({'label':label,**f});ax.imshow(plt.imread(d/'dynamic_396.png'));ax.set_title(label);ax.axis('off')
assert rows[0]['timestamp']==rows[1]['timestamp']
fig.suptitle('walking_halfsphere, same input frame 396: static desk/chairs masked in both runs')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(plots/('halfsphere_frame396_comparison.'+ext),dpi=240,bbox_inches='tight')
plt.close(fig)
r=list(csv.DictReader((new/'frames.csv').open()));r=[x for x in r if 370<=int(x['input_id'])<=420];ids=[int(x['input_id']) for x in r]
fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
ax[0].plot(ids,[float(x['reference_rotation_deg']) for x in r],label='Selected reference rotation (deg)');ax[0].axhline(3.5,color='gray',ls='--',label='Reference limit 3.5 deg');ax[0].set_ylabel('deg');ax[0].legend(fontsize=8)
ax[1].plot(ids,[float(x['pnp_inlier_ratio']) for x in r],label='PnP inlier ratio');ax[1].axhline(.5,color='gray',ls='--',label='Growth threshold 0.50');ax[1].axhline(.6,color='black',ls=':',label='Recovery threshold 0.60');ax[1].legend(fontsize=8)
ax[2].plot(ids,[int(x['unknown_pixels']) for x in r],label='Unknown mask pixels');ax[2].plot(ids,[int(x['growth_pixels']) for x in r],label='Growth pixels');ax[2].set_ylabel('pixels');ax[2].set_xlabel('Input frame');ax[2].legend(fontsize=8)
for a in ax:a.axvline(396,color='red',alpha=.5);a.grid(alpha=.2)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(plots/('halfsphere_frame396_gates.'+ext),dpi=240,bbox_inches='tight')
(out/'halfsphere_frame396_comparison.json').write_text(json.dumps(rows,indent=2))
# Fixed same-input historical M3 comparisons, explicitly not missing M5 controls.
paired=[]
for scene,old_name,frame in [('bonn_balloon','bonn_balloon',200),('bonn_moving_nonobstructing_box','bonn_box',371)]:
 before=root/'results/milestone3_revision'/old_name
 after=out/'runs'/scene/'Full_Phase2/repeat_1'
 pair=[];fig,axes=plt.subplots(1,2,figsize=(13,5))
 for axis,d,label in zip(axes,[before,after],['Historical M3 revision','Scheme A Full, trial 1']):
  record=next(x for x in csv.DictReader((d/'frames.csv').open()) if int(x['input_id'])==frame)
  pair.append({'label':label,'directory':str(d),**record})
  axis.imshow(plt.imread(d/f'dynamic_{frame}.png'));axis.set_title(label);axis.axis('off')
 assert pair[0]['timestamp']==pair[1]['timestamp']
 fig.suptitle(f'{scene}, identical input {frame}; historical comparison, not a rerun control')
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(plots/f'{scene}_frame{frame}_comparison.{ext}',dpi=240,bbox_inches='tight')
 plt.close(fig);paired.append({'scene':scene,'frame':frame,'records':pair})
(out/'bonn_same_frame_comparisons.json').write_text(json.dumps(paired,indent=2))
