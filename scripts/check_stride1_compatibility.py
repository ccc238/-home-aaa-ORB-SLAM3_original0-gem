#!/usr/bin/env python3
"""Compare revised stride=1/growth-off with immutable pre-revision commit dbd7f42.
Compiles a temporary renamed reference implementation; no fixture is generated
from the revised implementation. Run separately from the single-process build.
"""
import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default='dbd7f42')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='orb-stride1-') as temporary:
        directory = Path(temporary)
        for source, target in [('include/DynamicFilter.h', 'LegacyDynamicFilter.h'),
                               ('src/DynamicFilter.cc', 'LegacyDynamicFilter.cc')]:
            old = subprocess.check_output(['git', 'show', f'{args.reference}:{source}'], cwd=ROOT, text=True)
            (directory / target).write_text(old.replace('DynamicFilter', 'LegacyDynamicFilter').replace(
                'ORB_SLAM3_DYNAMIC_FILTER_H', 'ORB_SLAM3_LEGACY_DYNAMIC_FILTER_H'))
        (directory / 'compare.cc').write_text(r'''
#include "DynamicFilter.h"
#include "LegacyDynamicFilter.h"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>
using namespace ORB_SLAM3;
int main() {
  cv::setNumThreads(1);
  cv::Mat gray(480,640,CV_8U);cv::RNG rng(39);rng.fill(gray,cv::RNG::UNIFORM,0,255);
  cv::GaussianBlur(gray,gray,cv::Size(3,3),0.8);
  cv::Mat depth(480,640,CV_32F,cv::Scalar(3));
  cv::Mat K=(cv::Mat_<double>(3,3)<<500,0,320,0,500,240,0,0,1);
  std::vector<cv::KeyPoint> keys;
  for(int y=24;y<456;y+=12) for(int x=24;x<616;x+=12) keys.emplace_back(cv::Point2f(x,y),8);
  for(int recovery=0;recovery<2;++recovery) {
    DynamicFilter::Config cfg;cfg.ref_frame_stride=1;cfg.enable_depth_grow=false;
    cfg.enable_cluster=true;cfg.enable_recovery=recovery;
    LegacyDynamicFilter::Config oldcfg;oldcfg.enable_cluster=true;oldcfg.enable_recovery=recovery;
    DynamicFilter current(cfg);LegacyDynamicFilter previous(oldcfg);
    for(int t=0;t<12;++t) {
      cv::Mat image=gray.clone();
      const cv::Rect roi(180+4*t,140,200,160);
      gray(cv::Rect(180,140,200,160)).copyTo(image(roi));
      SegObject object;object.class_id=0;object.is_prior_dynamic=true;object.bbox=roi;
      object.mask=cv::Mat::zeros(gray.size(),CV_8U);object.mask(roi).setTo(255);
      const std::vector<SegObject> objects=t%3==0?std::vector<SegObject>{}:std::vector<SegObject>{object};
      cv::theRNG().state=73;
      auto a=current.FilterDynamicKeyPoints(image,depth,keys,objects,K,cv::Mat(),1+t/30.0);
      cv::theRNG().state=73;
      auto b=previous.FilterDynamicKeyPoints(image,depth,keys,objects,K,cv::Mat(),1+t/30.0);
      if(cv::norm(a.final_mask,b.final_mask,cv::NORM_INF)!=0 ||
         cv::norm(a.unknown_mask,b.unknown_mask,cv::NORM_INF)!=0 || a.dynamic!=b.dynamic ||
         a.recovered_objects!=b.recovered_objects || a.pose_inliers!=b.pose_inliers ||
         cv::norm(cv::Mat(a.Tcr),cv::Mat(b.Tcl),cv::NORM_INF)>1e-12)
        throw std::runtime_error("Stride1 differs from pre-revision implementation");
    }
  }
  std::cout<<"24 frames, recovery ON/OFF: stride1 + growth OFF exactly equals dbd7f42 PASS\n";
}
''')
        flags = shlex.split(subprocess.check_output(['pkg-config', '--cflags', '--libs', 'opencv4'], text=True))
        subprocess.run(['c++', '-std=c++14', '-O1', '-I'+str(ROOT/'include'), '-I'+str(directory),
                        str(directory/'compare.cc'), str(ROOT/'src/DynamicFilter.cc'),
                        str(directory/'LegacyDynamicFilter.cc'), '-o', str(directory/'compare')]+flags, check=True)
        subprocess.run([str(directory/'compare')], check=True)


if __name__ == '__main__':
    main()
