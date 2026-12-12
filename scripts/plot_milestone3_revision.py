#!/usr/bin/env python3
"""Compare retained original M3 measurements with revised reference/growth runs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old',type=Path,default=Path('results/milestone3'))
    parser.add_argument('--new',type=Path,default=Path('results/milestone3_revision'))
    args=parser.parse_args()
    for filename,scenes in [('bonn_comparison.png',[('bonn_box',322),('bonn_balloon',200)]),
                            ('tum_comparison.png',[('walking_dynamic',200),('sitting_recovery',200)])]:
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        for row,(scene,frame) in enumerate(scenes):
            for column,(root,label) in enumerate([(args.old,'Original M3, stride 1'),(args.new,'Revised M3, stride 5 + depth growth')]):
                axis=axes[row,column]
                axis.imshow(plt.imread(root/scene/f'dynamic_{frame}.png'))
                axis.set_title(f'{scene}, frame {frame}\n{label}',fontsize=10);axis.axis('off')
        fig.tight_layout();fig.savefig(args.new/filename,dpi=150);plt.close(fig)
    scenes=['walking_dynamic','sitting_recovery','bonn_box','bonn_balloon']
    targets=[0.025,0.01,0.05,0.04]
    fig,axis=plt.subplots(figsize=(9,4))
    index=np.arange(4)
    for offset,root,label in [(-0.18,args.old,'Original M3'),(0.18,args.new,'Revised M3')]:
        errors=[json.loads((root/scene/'metrics.json').read_text())['ate']['rmse'] for scene in scenes]
        bars=axis.bar(index+offset,errors,0.35,label=label)
        for bar,value in zip(bars,errors):axis.annotate(f'{value:.4f}',(bar.get_x()+bar.get_width()/2,value),ha='center',va='bottom',fontsize=8)
    for i,target in enumerate(targets):axis.plot([i-.4,i+.4],[target,target],'r--',label='Requested threshold' if i==0 else None)
    axis.set_xticks(index,['walking_xyz','sitting_static','Bonn box','Bonn balloon'])
    axis.set_yscale('log');axis.set_ylabel('ATE RMSE (m), fixed-scale SE(3) alignment')
    axis.grid(axis='y',alpha=.2);axis.legend();fig.tight_layout();fig.savefig(args.new/'ate_comparison.png',dpi=180)


if __name__=='__main__':main()
