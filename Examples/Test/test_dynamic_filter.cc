#include "DynamicFilter.h"
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>
using ORB_SLAM3::DynamicFilter;
void Check(bool x,const char* message) { if(!x) throw std::runtime_error(message); }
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
            Check(DynamicFilter::DepthResidual(Pc,Tcl,K,last_depth,ed)&&ed<1e-5,"static inverse depth error");
            Pc[0]+=0.2;
            Check(filter.IsAnomaly(DynamicFilter::SceneFlowResidual(Pl,Pc,Tcl),NAN),"0.2m motion missed");
            Pc=Pl+cv::Vec3d(0,0,translation+0.2);
            Check(DynamicFilter::DepthResidual(Pc,Tcl,K,last_depth,ed)&&std::abs(ed-0.2)<1e-12&&filter.IsAnomaly(NAN,ed),"0.2m depth motion missed");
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
    Check(DynamicFilter::DepthResidual(Pc,rotated,K,d,ed)&&ed<1e-12,"rotation inverse projection");
    Check(!DynamicFilter::DepthResidual(cv::Vec3d(0,0,-1),cv::Matx44d::eye(),K,d,ed),"negative projected depth");
    Check(!DynamicFilter::DepthResidual(cv::Vec3d(100,0,2),cv::Matx44d::eye(),K,d,ed),"out of bounds");
    d.setTo(0);Check(!DynamicFilter::DepthResidual(Pl,cv::Matx44d::eye(),K,d,ed),"invalid prior depth");
    Check(DynamicFilter::ValidDepth(0.2)&&DynamicFilter::ValidDepth(6.0)&&!DynamicFilter::ValidDepth(0.199)&&!DynamicFilter::ValidDepth(6.001)&&!DynamicFilter::ValidDepth(NAN),"depth limits");
    Check(!DynamicFilter::IsStatic(std::vector<double>(7,0.0)),"recovery count");
    Check(DynamicFilter::IsStatic(std::vector<double>(8,0.029)),"recovery valid");
    Check(!DynamicFilter::IsStatic(std::vector<double>(8,0.03)),"recovery strict threshold");
    Check(!filter.IsAnomaly(0.08,0.10)&&filter.IsAnomaly(0.081,NAN)&&filter.IsAnomaly(NAN,0.101),"anomaly strict OR");
    std::cout<<"Direction, rotation, invalid-depth/bounds, recovery boundaries PASS\n";
    cv::setNumThreads(1);
    cv::Mat gray(480,640,CV_8U);cv::RNG rng(17);rng.fill(gray,cv::RNG::UNIFORM,0,255);
    cv::GaussianBlur(gray,gray,cv::Size(3,3),0.8);
    cv::Mat metric(480,640,CV_32F,cv::Scalar(3));
    std::vector<cv::KeyPoint> keys;
    for(int y=24;y<456;y+=12) for(int x=24;x<616;x+=12) keys.emplace_back(cv::Point2f(x,y),8);
    ORB_SLAM3::SegObject person;person.is_prior_dynamic=true;
    person.mask=cv::Mat::zeros(gray.size(),CV_8U);person.mask(cv::Rect(180,140,240,200)).setTo(255);
    DynamicFilter::Config recovery;recovery.enable_recovery=true;
    DynamicFilter recover(recovery);
    auto first=recover.FilterDynamicKeyPoints(gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.0);
    Check(cv::countNonZero(first.final_mask)>0,"first-frame semantic protection");
    auto second=recover.FilterDynamicKeyPoints(gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.033);
    Check(second.pose_valid&&second.recovered_objects==1&&second.recovered_features>0&&cv::countNonZero(second.final_mask)==0,"stationary recovery pipeline");
    recovery.enable_recovery=false;DynamicFilter no_recover(recovery);
    no_recover.FilterDynamicKeyPoints(gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.0);
    auto kept=no_recover.FilterDynamicKeyPoints(gray,metric,keys,{person},cv::Mat(K),cv::Mat(),1.033);
    Check(cv::countNonZero(kept.final_mask)>0,"recovery off must retain prior mask");
    DynamicFilter::Config cluster;cluster.enable_cluster=true;DynamicFilter unknown(cluster);
    cv::Mat moving=gray.clone();gray(cv::Rect(180,140,240,200)).copyTo(moving(cv::Rect(196,140,240,200)));
    unknown.FilterDynamicKeyPoints(gray,metric,keys,{},cv::Mat(K),cv::Mat(),1.0);
    auto motion=unknown.FilterDynamicKeyPoints(moving,metric,keys,{},cv::Mat(K),cv::Mat(),1.033);
    Check(motion.pose_valid&&motion.seed_cells>0&&motion.clusters>0&&cv::countNonZero(motion.unknown_mask)>0,"unknown motion pipeline");
    unknown.Reset();
    auto reset=unknown.FilterDynamicKeyPoints(gray,metric,keys,{},cv::Mat(K),cv::Mat(),2.0);
    Check(!reset.pose_valid&&cv::countNonZero(reset.final_mask)==0,"reset temporal isolation");
    cv::Mat varying_depth(480,640,CV_32F);
    for(int y=0;y<varying_depth.rows;++y) for(int x=0;x<varying_depth.cols;++x) varying_depth.at<float>(y,x)=1.0f+0.002f*x+0.001f*y;
    const cv::Mat original_depth=varying_depth.clone();
    cv::Mat distortion=(cv::Mat_<double>(1,5)<<0.039903,-0.099343,-0.000730,-0.000144,0);
    DynamicFilter distorted(cluster);
    distorted.FilterDynamicKeyPoints(gray,varying_depth,keys,{},cv::Mat(K),distortion,1.0);
    Check(cv::norm(varying_depth,original_depth,cv::NORM_INF)==0,"depth rectification modified caller input");
    std::cout<<"Synthetic recovery/off, background PnP, LK motion clustering, reset and immutable distorted input PASS\nALL PASS\n";return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
