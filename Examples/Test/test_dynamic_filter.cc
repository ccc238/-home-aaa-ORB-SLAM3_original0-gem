#include "DynamicFilter.h"
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>
using ORB_SLAM3::DynamicFilter;
void Check(bool x,const char* message) { if(!x) throw std::runtime_error(message); }
DynamicFilter::Result Run(DynamicFilter& filter,const cv::Mat& gray,const cv::Mat& depth,
    const std::vector<cv::KeyPoint>& keys,const std::vector<ORB_SLAM3::SegObject>& objects,
    const cv::Mat& K,const cv::Mat& distortion,double timestamp) {
    auto result=filter.FilterDynamicKeyPoints(gray,depth,keys,objects,K,distortion,timestamp);
    filter.RecordTrackedPose(timestamp,cv::Matx44d::eye());return result;
}
int main() {
 try {
    DynamicFilter::Config config;DynamicFilter filter(config);
    const cv::Matx33d K(500,0,320,0,500,240,0,0,1);
    for(double translation:{0.0,0.5}) {
        cv::Matx44d Tcw=cv::Matx44d::eye(),Tlw=cv::Matx44d::eye();Tcw(2,3)=translation;
        const auto Tcl=DynamicFilter::RelativePose(Tcw,Tlw);
        cv::Mat last_depth(480,640,CV_32F,cv::Scalar(2.0));
        for(int y=80;y<=400;y+=40) for(int x=80;x<=560;x+=40) {
            const auto Pl=DynamicFilter::BackProject(cv::Point2f(x,y),2.0,K);
            cv::Vec3d Pc=Pl+cv::Vec3d(0,0,translation);
            Check(DynamicFilter::SceneFlowResidual(Pl,Pc,Tcl)<1e-5,"static scene-flow error");
            double ed;
            Check(DynamicFilter::DepthResidual(Pc,Tcl,K,last_depth,ed)&&std::abs(ed)<1e-5,"static inverse depth error");
            Pc[0]+=0.2;
            Check(filter.IsAnomaly(DynamicFilter::SceneFlowResidual(Pl,Pc,Tcl),NAN),"0.2m motion missed");
            Pc=Pl+cv::Vec3d(0,0,translation+0.2);
            Check(DynamicFilter::DepthResidual(Pc,Tcl,K,last_depth,ed)&&std::abs(ed-0.2)<1e-12&&!filter.IsAnomaly(NAN,ed),"positive depth disocclusion must be exempt");
            Pc=Pl+cv::Vec3d(0,0,translation-0.2);
            Check(DynamicFilter::DepthResidual(Pc,Tcl,K,last_depth,ed)&&std::abs(ed+0.2)<1e-12&&filter.IsAnomaly(NAN,ed),"foreground depth intrusion missed");
        }
        std::cout<<"Test 1: Tcw Z translation "<<translation<<"m PASS (117 static points + moving points)\n";
    }
    cv::Matx44d Tlw=cv::Matx44d::eye(),Tcw=cv::Matx44d::eye();
    Tlw(0,3)=1.2;Tcw(0,3)=1.5;Tcw(2,3)=0.5;
    const auto Tcl=DynamicFilter::RelativePose(Tcw,Tlw);
    Check(std::abs(Tcl(0,3)-0.3)<1e-12&&Tcl(2,3)==0.5,"relative world pose direction");
    const double angle=0.2;cv::Matx44d rotated(std::cos(angle),0,std::sin(angle),0.1,0,1,0,-0.2,-std::sin(angle),0,std::cos(angle),0.3,0,0,0,1);
    const cv::Vec3d Pl(0,0,2),Pc(2*std::sin(angle)+0.1,-0.2,2*std::cos(angle)+0.3);
    cv::Mat d(480,640,CV_32F,cv::Scalar(2));double ed;
    Check(DynamicFilter::SceneFlowResidual(Pl,Pc,rotated)<1e-12,"rotation scene flow");
    Check(DynamicFilter::DepthResidual(Pc,rotated,K,d,ed)&&std::abs(ed)<1e-12,"rotation inverse projection");
    Check(!DynamicFilter::DepthResidual(cv::Vec3d(0,0,-1),cv::Matx44d::eye(),K,d,ed),"negative projected depth");
    Check(!DynamicFilter::DepthResidual(cv::Vec3d(100,0,2),cv::Matx44d::eye(),K,d,ed),"out of bounds");
    d.setTo(0);Check(!DynamicFilter::DepthResidual(Pl,cv::Matx44d::eye(),K,d,ed),"invalid prior depth");
    Check(DynamicFilter::ValidDepth(0.2)&&DynamicFilter::ValidDepth(6.0)&&!DynamicFilter::ValidDepth(0.199)&&!DynamicFilter::ValidDepth(6.001)&&!DynamicFilter::ValidDepth(NAN),"depth limits");
    Check(!DynamicFilter::IsStatic(std::vector<double>(7,0.0)),"recovery count");
    Check(DynamicFilter::IsStatic(std::vector<double>(8,0.029)),"recovery valid");
    Check(!DynamicFilter::IsStatic(std::vector<double>(8,0.03)),"recovery strict threshold");
    Check(!filter.IsAnomaly(0.08,-0.10)&&filter.IsAnomaly(0.081,NAN)&&filter.IsAnomaly(NAN,-0.101)&&!filter.IsAnomaly(NAN,0.101),"signed anomaly strict boundaries");
    d.setTo(1.5);
    Check(DynamicFilter::DepthResidual(cv::Vec3d(0,0,4),cv::Matx44d::eye(),K,d,ed)&&ed==2.5&&!filter.IsAnomaly(NAN,ed),"+2.5m disocclusion");
    d.setTo(4);
    Check(DynamicFilter::DepthResidual(cv::Vec3d(0,0,1.5),cv::Matx44d::eye(),K,d,ed)&&ed==-2.5&&filter.IsAnomaly(NAN,ed),"-2.5m foreground intrusion");
    cv::Mat ref_prior=cv::Mat::zeros(d.size(),CV_8U);ref_prior(cv::Rect(310,230,20,20)).setTo(255);
    Check(!DynamicFilter::DepthResidual(cv::Vec3d(0,0,1.5),cv::Matx44d::eye(),K,d,ed,ref_prior)&&!std::isfinite(ed),"reference prior must exempt projected point");
    Check(filter.AllowDepthGrowth(4.0,0.50)&&!filter.AllowDepthGrowth(4.001,1)&&!filter.AllowDepthGrowth(0,0.499),"growth rotation/inlier gates");
    Check(filter.AllowRecovery(3.0,0.60,4)&&!filter.AllowRecovery(3.001,1,4)&&!filter.AllowRecovery(0,0.599,4),"recovery rotation/inlier gates");
    Check(!filter.NeedsFallback(true,55,.55,3.5,.15),"large unknown object ratio .55 must retain long reference");
    Check(filter.NeedsFallback(true,35,.35,3.5,.15),"ratio .35 must fallback");
    Check(!filter.NeedsFallback(true,30,.40,4.0,.18),"inclusive fallback boundaries");
    Check(filter.NeedsFallback(true,29,.55,0,0)&&filter.NeedsFallback(true,55,.55,4.001,0)&&filter.NeedsFallback(true,55,.55,0,.18001),"fallback count rotation translation limits");
    for(int age:{1,3,4,5}) Check((filter.AllowRecovery(0,1,age)&&DynamicFilter::IsStatic(std::vector<double>(8,.01)))==(age>=4),"recovery minimum reference age");
    Check(!filter.AllowDepthGrowth(NAN,1)&&!filter.AllowRecovery(0,NAN,4),"nonfinite confidence gates");
    cv::Matx44d clamped=cv::Matx44d::eye();clamped(0,0)+=1e-12;
    Check(DynamicFilter::RotationDegrees(clamped)==0,"rotation acos clamp");
    std::cout<<"Direction, rotation, invalid-depth/bounds, recovery boundaries PASS\n";
    cv::setNumThreads(1);
    cv::Mat gray(480,640,CV_8U);cv::RNG rng(17);rng.fill(gray,cv::RNG::UNIFORM,0,255);
    cv::GaussianBlur(gray,gray,cv::Size(3,3),0.8);
    cv::Mat metric(480,640,CV_32F,cv::Scalar(3));
    std::vector<cv::KeyPoint> keys;
    for(int y=24;y<456;y+=12) for(int x=24;x<616;x+=12) keys.emplace_back(cv::Point2f(x,y),8);
    for(double step_deg:{0.8,5.0}) {
        DynamicFilter adaptive(config);DynamicFilter::Result result;
        for(int t=0;t<=5;++t) {
            const double angle=t*step_deg*CV_PI/180;
            const cv::Matx33d R(std::cos(angle),-std::sin(angle),0,std::sin(angle),std::cos(angle),0,0,0,1);
            cv::Mat image;cv::warpPerspective(gray,image,cv::Mat(K*R*K.inv()),gray.size());
            result=Run(adaptive,image,metric,keys,{},cv::Mat(K),cv::Mat(),10+t/30.0);
            cv::Matx44d pose=cv::Matx44d::eye();for(int r=0;r<3;++r) for(int c=0;c<3;++c) pose(r,c)=R(r,c);
            adaptive.RecordTrackedPose(10+t/30.0,pose);
        }
        Check(result.pose_valid&&result.reference_trials<=2,"bounded rotation PnP attempts");
        if(step_deg==0.8) Check(result.reference_age==4&&result.reference_trials==1,"pose-preselected oldest rotation-safe reference");
        else Check(result.reference_age==1&&result.reference_trials==1&&!result.depth_grow_allowed&&!result.recovery_allowed,"high rotation previous-frame fallback");
    }
    DynamicFilter accelerating(config);DynamicFilter::Result fallback;
    for(int t=0;t<=5;++t) {
        const double angle=(t==5?6.2:t*0.8)*CV_PI/180;
        const cv::Matx33d R(std::cos(angle),-std::sin(angle),0,std::sin(angle),std::cos(angle),0,0,0,1);
        cv::Mat image;cv::warpPerspective(gray,image,cv::Mat(K*R*K.inv()),gray.size());
        fallback=Run(accelerating,image,metric,keys,{},cv::Mat(K),cv::Mat(),15+t/30.0);
        cv::Matx44d pose=cv::Matx44d::eye();for(int r=0;r<3;++r) for(int c=0;c<3;++c) pose(r,c)=R(r,c);
        accelerating.RecordTrackedPose(15+t/30.0,pose);
    }
    Check(fallback.pose_valid&&fallback.reference_fallback&&fallback.reference_age==1&&fallback.reference_trials==2,"accelerated current rotation must permit exactly one fallback");
    DynamicFilter translated(config);DynamicFilter::Result selected;
    for(int t=0;t<7;++t) {
        cv::Matx44d pose=cv::Matx44d::eye();pose(0,3)=t*0.045;
        cv::Matx33d H=cv::Matx33d::eye();H(0,2)=t*0.045*500/3;
        cv::Mat image;cv::warpPerspective(gray,image,cv::Mat(H),gray.size());
        selected=Run(translated,image,metric,keys,{},cv::Mat(K),cv::Mat(),20+t/30.0);
        translated.RecordTrackedPose(20+t/30.0,pose);
    }
    Check(selected.pre_reference_age==3&&selected.pre_reference_translation_m<=0.12,"translation preselection must shrink baseline");
    Check(selected.reference_trials==1&&!selected.reference_fallback,"pose preselection must not repeat unnecessary LK/PnP");
    Check(filter.MergeInstance(31,100)&&!filter.MergeInstance(30,100)&&!filter.MergeInstance(29,100),"strict 0.30 instance merge boundary");
    cv::Mat reliable=cv::Mat::zeros(10,10,CV_8U);reliable.at<uchar>(9,9)=255;
    for(int count:{22,35,36}) {
        DynamicFilter::Result guarded;guarded.unknown_mask=cv::Mat::zeros(10,10,CV_8U);
        for(int i=0;i<count;++i) guarded.unknown_mask.at<uchar>(i/10,i%10)=255;
        guarded.final_mask=cv::Mat::zeros(10,10,CV_8U);guarded.recovered_objects=1;
        Check(filter.GuardUnknownMask(guarded,reliable)==(count>35),"strict unknown-area guard threshold");
        Check(cv::countNonZero(guarded.unknown_mask)==(count>35?0:count),"unknown mask guard retention");
        if(count>35) Check(cv::countNonZero(guarded.final_mask)==1&&guarded.final_mask.at<uchar>(9,9)&&guarded.recovered_objects==0,"guard must restore reliable prior despite recovery");
    }
    std::cout<<"Pose preselection, bounded LK/PnP, mask sanity guard and 0.30 merge PASS\n";
    ORB_SLAM3::SegObject person;person.class_id=0;person.confidence=1;person.bbox=cv::Rect(180,140,240,200);person.is_prior_dynamic=true;
    person.mask=cv::Mat::zeros(gray.size(),CV_8U);person.mask(cv::Rect(180,140,240,200)).setTo(255);
    DynamicFilter::Config recovery;recovery.enable_recovery=true;
    DynamicFilter recover(recovery);
    auto first=Run(recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.0);
    Check(cv::countNonZero(first.final_mask)>0,"first-frame semantic protection");
    auto second=Run(recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.033);
    Check(second.pose_valid&&!second.recovery_allowed&&second.recovered_objects==0,"short baseline must preserve prior");
    Run(recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.066);
    auto third=Run(recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.099);
    Check(!third.recovery_allowed&&third.recovered_objects==0,"age3 must preserve prior");
    second=Run(recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.132);
    Check(second.reference_age==4&&second.pose_valid&&second.recovered_objects==1&&second.recovered_features>0&&cv::countNonZero(second.final_mask)==0,"stationary recovery pipeline");
    recovery.enable_recovery=false;DynamicFilter no_recover(recovery);
    Run(no_recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.0);
    auto kept=Run(no_recover,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.033);
    Check(cv::countNonZero(kept.final_mask)>0,"recovery off must retain prior mask");
    DynamicFilter::Config cluster;cluster.enable_cluster=true;DynamicFilter unknown(cluster);
    cv::Mat moving=gray.clone();gray(cv::Rect(180,140,240,200)).copyTo(moving(cv::Rect(196,140,240,200)));
    Run(unknown,gray,metric,keys,{},cv::Mat(K),cv::Mat(),1.0);
    auto motion=Run(unknown,moving,metric,keys,{},cv::Mat(K),cv::Mat(),1.033);
    Check(motion.pose_valid&&motion.seed_cells>0&&motion.clusters>0&&cv::countNonZero(motion.unknown_mask)>0,"unknown motion pipeline");
    unknown.Reset();
    auto reset=Run(unknown,gray,metric,keys,{},cv::Mat(K),cv::Mat(),2.0);
    Check(!reset.pose_valid&&cv::countNonZero(reset.final_mask)==0,"reset temporal isolation");
    cv::Mat varying_depth(480,640,CV_32F);
    for(int y=0;y<varying_depth.rows;++y) for(int x=0;x<varying_depth.cols;++x) varying_depth.at<float>(y,x)=1.0f+0.002f*x+0.001f*y;
    const cv::Mat original_depth=varying_depth.clone();
    cv::Mat distortion=(cv::Mat_<double>(1,5)<<0.039903,-0.099343,-0.000730,-0.000144,0);
    DynamicFilter distorted(cluster);
    Run(distorted,gray,varying_depth,keys,{},cv::Mat(K),distortion,1.0);
    Check(cv::norm(varying_depth,original_depth,cv::NORM_INF)==0,"depth rectification modified caller input");
    // Reference indices, warm-up and genuinely tracked slow motion (no GT input).
    DynamicFilter::Config one_cfg;one_cfg.enable_recovery=true;one_cfg.ref_frame_stride=1;
    one_cfg.enable_depth_grow=false;
    DynamicFilter::Config five_cfg=one_cfg;five_cfg.ref_frame_stride=5;
    DynamicFilter one(one_cfg),five(five_cfg),stationary(five_cfg);
    DynamicFilter::Result single_result,long_result,stationary_result;
    for(int t=0;t<8;++t) {
        cv::Mat image=gray.clone();
        const cv::Rect source(180,140,240,200),target(180+4*t,140,240,200);
        gray(source).copyTo(image(target));
        auto moving_person=person;moving_person.bbox=target;
        moving_person.mask=cv::Mat::zeros(gray.size(),CV_8U);moving_person.mask(target).setTo(255);
        single_result=Run(one,image,metric,keys,{moving_person},cv::Mat(K),cv::Mat(),1.0+t/30.0);
        long_result=Run(five,image,metric,keys,{moving_person},cv::Mat(K),cv::Mat(),1.0+t/30.0);
        stationary_result=Run(stationary,gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.0+t/30.0);
        Check(single_result.reference_frame_id==static_cast<uint64_t>(std::max(0,t-1)),"stride1 reference index");
        Check(long_result.reference_frame_id==static_cast<uint64_t>(std::max(0,t-5)),"stride5 reference/warm-up index");
        Check(long_result.reference_age==std::min(t,5),"reference age");
        if(t==5) {
            Check(single_result.recovered_objects==0&&!single_result.recovery_allowed,"single-frame slow object minimum recovery age guard");
            Check(long_result.pose_valid&&long_result.recovered_objects==0,"stride5 must reject slowly moving prior object");
            Check(long_result.instance_motion.at(0).median_e3d>0.08,"five-frame motion must cross 0.08m");
            Check(stationary_result.recovered_objects==1,"stride5 must recover stationary instance");
        }
    }
    const cv::Matx44d identity=cv::Matx44d::eye();
    Check(!filter.IsAnomaly(DynamicFilter::SceneFlowResidual(cv::Vec3d(0,0,2),cv::Vec3d(0.02,0,2),identity),NAN),"slow per-frame control");
    Check(filter.IsAnomaly(DynamicFilter::SceneFlowResidual(cv::Vec3d(0,0,2),cv::Vec3d(0.10,0,2),identity),NAN),"slow five-frame detection");
    Check(DynamicFilter::IsStatic(std::vector<double>(8,0.01))&&!DynamicFilter::IsStatic(std::vector<double>(8,0.05)),"recovery same long baseline");
    five.Reset();
    auto cleared=Run(five,gray,metric,keys,{},cv::Mat(K),cv::Mat(),3.0);
    Check(cleared.frame_id==0&&cleared.reference_age==0&&!cleared.pose_valid,"history reset restarts frame numbering");
    auto gap=Run(five,gray,metric,keys,{},cv::Mat(K),cv::Mat(),4.0);
    Check(gap.frame_id==0&&!gap.pose_valid,"adjacent timestamp gap clears history");
    // Fixed seed depth: interior completion without crossing the background or radius.
    cv::Mat grow_depth(480,640,CV_32F,cv::Scalar(4));
    grow_depth(cv::Rect(300,220,100,80)).setTo(2);
    std::vector<cv::Point2f> seed_points{{324,244},{328,248},{332,252}};
    DynamicFilter::Config grow_cfg;DynamicFilter grow_filter(grow_cfg);
    cv::Mat empty_prior=cv::Mat::zeros(gray.size(),CV_8U);
    auto filled=grow_filter.GrowDepthRegion(grow_depth,empty_prior,seed_points);
    Check(cv::countNonZero(filled)>7500&&filled.at<uchar>(260,390)&&!filled.at<uchar>(260,450),"depth interior completion/background boundary");
    grow_depth.at<float>(260,360)=2.15f;grow_depth.at<float>(260,364)=2.149f;
    grow_depth.at<float>(264,364)=0;
    filled=grow_filter.GrowDepthRegion(grow_depth,empty_prior,seed_points);
    Check(!filled.at<uchar>(260,360)&&filled.at<uchar>(260,364)&&!filled.at<uchar>(264,364),"strict 0.15m depth band and invalid depths");
    cv::Mat barrier=empty_prior.clone();barrier(cv::Rect(348,0,8,480)).setTo(255);
    filled=grow_filter.GrowDepthRegion(grow_depth,barrier,seed_points);
    Check(!filled.at<uchar>(260,348)&&!filled.at<uchar>(260,390),"prior barrier blocks traversal");
    grow_cfg.depth_grow_max_radius=40;DynamicFilter limited(grow_cfg);
    grow_depth.setTo(2);
    filled=limited.GrowDepthRegion(grow_depth,empty_prior,seed_points);
    Check(filled.at<uchar>(260,360)&&!filled.at<uchar>(260,400),"fixed maximum radius");
    // A ramp must not allow iterative depth drift beyond the fixed seed band.
    for(int y=0;y<480;++y) for(int x=340;x<640;++x) grow_depth.at<float>(y,x)=2+(x-340)*0.01f;
    filled=grow_filter.GrowDepthRegion(grow_depth,empty_prior,seed_points);
    Check(!filled.at<uchar>(260,380),"growth must not chain depth increments");
    std::cout<<"Stride1/5 indices, slow motion, stationary recovery, reset and bounded depth growth PASS\n";
    std::cout<<"Synthetic recovery/off, background PnP, LK motion clustering, reset and immutable distorted input PASS\nALL PASS\n";return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
