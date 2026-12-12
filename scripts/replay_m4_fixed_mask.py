#!/usr/bin/env python3
"""Replay revised extraction on frozen original M4 crowd frame 450, no SLAM/GT.
Compile the same extractor source in a temporary directory, after live runs.
This isolates mask input; it does not measure pose accuracy or end-to-end gain.
"""
import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=ROOT/'results/milestone4_v3')
p.add_argument('--sequence',type=Path,default=Path('/home/aaa/Datasets/BONN/rgbd_bonn_crowd'))
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='orb-m4-fixed-mask-') as temporary:
    directory=Path(temporary);source=directory/'replay.cc';binary=directory/'replay'
    source.write_text(r'''
#include "ORBextractor.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <iomanip>
int main(int argc,char** argv) {
 try {
    cv::setNumThreads(1);
    const std::string sequence=argv[1],old=argv[2],association=argv[3],output=argv[4];
    std::ifstream associations(association);std::string line,rgb_path,depth_path;int frame=0;
    while(std::getline(associations,line)) {
        if(line.empty()||line[0]=='#') continue;
        double rgb_stamp,depth_stamp;std::istringstream row(line);
        if(!(row>>rgb_stamp>>rgb_path>>depth_stamp>>depth_path)) throw std::runtime_error("Malformed association");
        if(frame++==450) break;
    }
    if(frame!=451) throw std::runtime_error("Missing frame450 association");
    cv::Mat bgr=cv::imread(sequence+"/"+rgb_path),gray,depth;
    cv::cvtColor(bgr,gray,cv::COLOR_BGR2GRAY);
    cv::imread(sequence+"/"+depth_path,cv::IMREAD_UNCHANGED).convertTo(depth,CV_32F,float(1.0/5000.0));
    cv::Mat mask=cv::imread(old+"/final_mask_450.png",cv::IMREAD_GRAYSCALE);
    if(mask.empty()) throw std::runtime_error("Missing frozen mask");
    std::ifstream features(old+"/features_450.csv");std::getline(features,line);
    std::vector<cv::KeyPoint> existing;
    while(std::getline(features,line)) {
        std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
        int index,dynamic,has_map,compensated;float x,y;
        if(!(row>>index>>x>>y>>dynamic>>has_map>>compensated)) throw std::runtime_error("Malformed original features");
        if(!dynamic && !compensated) existing.emplace_back(x,y,8);
    }
    // Original v1 RGB-D debug CSV mistakenly redistorted already-raw keys.
    // Invert that display projection; its 6-digit CSV precision limits accuracy.
    cv::FileStorage settings(old+"/settings.yaml",cv::FileStorage::READ);
    cv::Mat K=(cv::Mat_<double>(3,3)<<(double)settings["Camera1.fx"],0,(double)settings["Camera1.cx"],
        0,(double)settings["Camera1.fy"],(double)settings["Camera1.cy"],0,0,1);
    cv::Mat distortion=(cv::Mat_<double>(1,4)<<(double)settings["Camera1.k1"],(double)settings["Camera1.k2"],
        (double)settings["Camera1.p1"],(double)settings["Camera1.p2"]);
    std::vector<cv::Point2f> displayed,raw;
    for(const auto& key:existing) displayed.push_back(key.pt);
    cv::undistortPoints(displayed,raw,K,distortion,cv::Mat(),K,cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,50,1e-12));
    for(size_t i=0;i<existing.size();++i) existing[i].pt=raw[i];
    ORB_SLAM3::ORBextractor extractor(1000,1.2,8,20,7);
    auto plan=extractor.PlanCompensation(mask,existing.size(),true,.35,250,20,7);
    cv::Mat safe=extractor.CompensationMask(mask,plan.margin),descriptors;
    std::vector<cv::KeyPoint> extra;
    if(plan.triggered) extractor.ExtractCompensate(gray,safe,depth,extra,descriptors,plan.budget,plan.ini,plan.min,existing);
    cv::Mat tint=bgr.clone(),visual;
    tint.setTo(cv::Scalar(0,0,255),mask);cv::addWeighted(bgr,.55,tint,.45,0,visual);
    for(const auto& key:existing) cv::circle(visual,key.pt,1,cv::Scalar(0,255,0),-1);
    std::ofstream csv(output+"/fixed_mask_450_features.csv");csv<<"raw_u,raw_v,octave,response,depth_m\n";
    for(const auto& key:extra) {
        float d=depth.at<float>(int(key.pt.y),int(key.pt.x));
        if(mask.at<uchar>(cvRound(key.pt.y),cvRound(key.pt.x)) || !std::isfinite(d) || d<.2f || d>6.f)
            throw std::runtime_error("Frozen-mask candidate failed mask/depth audit");
        csv<<key.pt.x<<','<<key.pt.y<<','<<key.octave<<','<<key.response<<','<<d<<'\n';
        cv::circle(visual,key.pt,1,cv::Scalar(255,255,0),-1);
    }
    cv::rectangle(visual,cv::Rect(0,0,640,45),cv::Scalar(0,0,0),-1);
    cv::putText(visual,"FROZEN original M4 mask, frame450; no pose optimization",cv::Point(5,17),cv::FONT_HERSHEY_SIMPLEX,.45,cv::Scalar(255,255,255),1);
    cv::putText(visual,"margin="+std::to_string(plan.margin)+" native="+std::to_string(existing.size())+" added="+std::to_string(extra.size()),cv::Point(5,36),cv::FONT_HERSHEY_SIMPLEX,.45,cv::Scalar(255,255,255),1);
    cv::imwrite(output+"/fixed_mask_450.png",visual);
    std::ofstream json(output+"/fixed_mask_450.json");
    json<<std::setprecision(16)<<"{\"ratio\":"<<plan.ratio<<",\"native_static\":"<<existing.size()
        <<",\"margin\":"<<plan.margin<<",\"budget\":"<<plan.budget<<",\"added\":"<<extra.size()
        <<",\"valid_mask_and_depth\":true,\"pose_evaluated\":false}\n";
    std::cout<<"Frozen mask: static="<<existing.size()<<" margin="<<plan.margin<<" added="<<extra.size()<<'\n';
    return 0;
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
''')
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','opencv4'],text=True))
    subprocess.run(['c++','-std=c++11','-O1','-I'+str(ROOT/'include'),str(source),str(ROOT/'src/ORBextractor.cc'),'-o',str(binary)]+flags,check=True)
    subprocess.run([str(binary),str(a.sequence),str(ROOT/'results/milestone4/bonn_crowd_on'),
                    str(ROOT/'results/milestone4/bonn_crowd_associations.txt'),str(a.output.resolve())],check=True)
