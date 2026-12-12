#!/usr/bin/env python3
"""Render unmodified debug overlays and paired M4 measurements."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SCENES=['bonn_balloon','walking_xyz','bonn_crowd','walking_halfsphere']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('results/milestone4_revision'));a=p.parse_args()
    summaries=json.loads((a.root/'validation.json').read_text())
    selected={}
    fig,axes=plt.subplots(4,2,figsize=(13,19))
    for row,scene in enumerate(SCENES):
        off=a.root/(scene+'_off');on=a.root/(scene+'_on')
        off_rows=list(csv.DictReader((off/'frames.csv').open()))
        on_rows=list(csv.DictReader((on/'frames.csv').open()))
        if scene=='bonn_balloon':frame=200
        elif scene=='bonn_crowd':frame=450
        else:
            ids=[i for i in range(50,min(len(off_rows),len(on_rows)),50) if
                 (off/f'dynamic_{i}.png').exists() and (on/f'dynamic_{i}.png').exists()]
            frame=max(ids,key=lambda i:float(off_rows[i]['occlusion_ratio']))
        selected[scene]=frame
        for col,(directory,rows,label) in enumerate([(off,off_rows,'OFF'),(on,on_rows,'ON')]):
            axis=axes[row,col];axis.imshow(plt.imread(directory/f'dynamic_{frame}.png'))
            r=rows[frame]
            axis.set_title(f'{scene}, frame {frame}, compensation {label}\n'
                f'occ={float(r["occlusion_ratio"]):.3f}, static={r["static_after"]}, inliers={r["static_inliers"]}, added={r["compensated_features"]}',fontsize=10)
            axis.axis('off')
    fig.suptitle('Red: dynamic mask; green: original retained features; cyan: compensation features',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.98));fig.savefig(a.root/'high_occlusion_comparison.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(17,9))
    for row,(scene,frame) in enumerate([('bonn_balloon',200),('bonn_crowd',450)]):
        for col,(directory,label) in enumerate([(Path('results/milestone4')/(scene+'_on'),'Original M4 ON (legacy point display)'),
                                                (a.root/(scene+'_off'),'Revised OFF'),(a.root/(scene+'_on'),'Revised ON')]):
            axis=axes[row,col];axis.imshow(plt.imread(directory/f'dynamic_{frame}.png'))
            data=list(csv.DictReader((directory/'frames.csv').open()))[frame]
            axis.set_title(f'{scene}, {frame}, {label}\nstatic={data["static_after"]}, added={data["compensated_features"]}, inliers={data["static_inliers"]}',fontsize=10)
            axis.axis('off')
    fig.tight_layout();fig.savefig(a.root/'revision_comparison.png',dpi=150);plt.close(fig)
    (a.root/'screenshot_frames.json').write_text(json.dumps(selected,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(15,4));index=np.arange(len(SCENES))
    for offset,switch in [(-.18,'off'),(.18,'on')]:
        metrics=[summaries['runs'][scene+'_'+switch] for scene in SCENES]
        for axis,key,label in [(axes[0],'ate','ATE RMSE (m)'),(axes[1],'static_inliers','Mean static inliers')]:
            values=[m[key]['rmse' if key=='ate' else 'mean'] for m in metrics]
            bars=axis.bar(index+offset,values,.35,label=switch.upper())
            for bar,value in zip(bars,values):axis.annotate(f'{value:.4f}' if key=='ate' else f'{value:.1f}',
                (bar.get_x()+bar.get_width()/2,value),ha='center',va='bottom',fontsize=7)
            axis.set_ylabel(label)
    values=[summaries['runs'][s+'_on']['compensation']['triggered_mean']['compensation_ms'] for s in SCENES]
    axes[2].bar(index,values,color='steelblue');axes[2].set_ylabel('Mean compensation time, triggered frames (ms)')
    for axis in axes:
        axis.set_xticks(index,['balloon','walking_xyz','crowd','halfsphere']);axis.tick_params(axis='x',rotation=20);axis.grid(axis='y',alpha=.2)
    axes[0].set_yscale('log');axes[0].legend();axes[1].legend();fig.tight_layout();fig.savefig(a.root/'metrics_comparison.png',dpi=170)

if __name__=='__main__':main()
