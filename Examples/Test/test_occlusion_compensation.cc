#include "ORBextractor.h"
#include <iostream>
#include <stdexcept>
#include <limits>
using namespace ORB_SLAM3;
static void require(bool condition,const char* message) {if(!condition) throw std::runtime_error(message);}
int main() {
 try {
    cv::setNumThreads(1);
    cv::Mat mask(480,640,CV_8U,cv::Scalar(0));
    auto p=ORBextractor::PlanCompensation(mask,250,true,0.35,250,20,7);
    require(!p.triggered && p.ratio==0 && p.ini==20 && p.min==7,"No trigger at static equality");
    mask.colRange(0,224).setTo(255);
    p=ORBextractor::PlanCompensation(mask,250,true,0.35,250,20,7);
    require(!p.triggered && std::abs(p.ratio-0.35)<1e-12,"Occlusion comparison must be strict");
    mask.col(224).setTo(255);
    require(ORBextractor::PlanCompensation(mask,300,true,0.35,250,20,7).triggered,"Ratio trigger");
    require(!ORBextractor::PlanCompensation(mask,350,true,0.35,250,20,7).triggered,"350 equality must not trigger");
    require(!ORBextractor::PlanCompensation(mask,590,true,0.35,250,20,7).triggered,"Healthy high-occlusion frame must not trigger");
    require(!ORBextractor::PlanCompensation(mask,0,false,0.35,250,20,7).triggered,"Disabled must not trigger");
    mask.setTo(0);
    require(ORBextractor::PlanCompensation(mask,249,true,0.35,250,20,7).triggered,"Static count trigger");
    mask.setTo(255);p=ORBextractor::PlanCompensation(mask,0,true,0.35,250,20,7);
    require(p.ratio==1 && p.ini==12 && p.min==7,"FAST floors 12/7");
    mask.setTo(0);mask.colRange(0,192).setTo(255);
    p=ORBextractor::PlanCompensation(mask,0,true,0.35,250,20,7);
    require(p.ini==14 && p.min==7,"FAST formula floor");
    require(p.budget==380 && p.margin==14,"380 target and fixed margin");
    mask.setTo(255);p=ORBextractor::PlanCompensation(mask,200,true,0.35,250,20,7);
    require(p.budget==180 && p.margin==14 && !p.triggered,"Extreme occlusion must abstain with margin unchanged");
    mask.setTo(0);mask.colRange(0,448).setTo(255);
    require(ORBextractor::PlanCompensation(mask,300,true,.35,250,20,7).margin==14,".70 margin boundary must be strict");
    mask.col(448).setTo(255);
    require(ORBextractor::PlanCompensation(mask,300,true,.35,250,20,7).margin==14,"Fixed margin even above .70");
    mask.setTo(0);mask.colRange(0,192).setTo(255);
    cv::Mat metric_depth(mask.size(),CV_32F,cv::Scalar(2));
    cv::Mat gray(mask.size(),CV_8U);cv::RNG rng(53);rng.fill(gray,cv::RNG::UNIFORM,0,256);
    ORBextractor extractor(400,1.2,8,20,7);
    std::vector<cv::KeyPoint> normal_before,normal_after,extra;
    cv::Mat desc_before,desc_after,desc;
    std::vector<int> overlap{0,0};
    extractor(gray,cv::Mat(),normal_before,desc_before,overlap);
    cv::Mat safe;cv::bitwise_not(mask,safe);
    extractor.ExtractCompensate(gray,safe,metric_depth,extra,desc,250,p.ini,p.min,normal_before);
    require(extra.size()>30 && extra.size()<=250 && desc.rows==int(extra.size()) && desc.cols==32,"Compensation descriptors/budget");
    for(const auto& key:extra) {
        require(mask.at<uchar>(cvRound(key.pt.y),cvRound(key.pt.x))==0,"Compensation entered dynamic mask");
        for(const auto& original:normal_before) require(cv::norm(key.pt-original.pt)>4,"Duplicate original feature");
    }
    extractor(gray,cv::Mat(),normal_after,desc_after,overlap);
    require(normal_before.size()==normal_after.size() && cv::norm(desc_before,desc_after,cv::NORM_INF)==0,"Normal extraction changed");
    for(size_t i=0;i<normal_before.size();++i) require(normal_before[i].pt==normal_after[i].pt,"Normal keypoint changed");
    safe.setTo(0);extractor.ExtractCompensate(gray,safe,metric_depth,extra,desc,250,12,7);
    require(extra.empty() && desc.empty(),"All-dynamic frame produced static features");
    cv::Mat narrow(gray.size(),CV_8U,cv::Scalar(255));narrow.colRange(300,310).setTo(0);
    auto extreme=ORBextractor::PlanCompensation(narrow,20,true,.35,250,20,7);
    require(!extreme.triggered && extreme.margin==14,"Extreme narrow strip must abstain");
    require(cv::countNonZero(ORBextractor::CompensationMask(narrow,14))==0,"14px margin erodes unsafe thin strip");
    mask.setTo(0);mask.colRange(0,480).setTo(255);
    require(ORBextractor::PlanCompensation(mask,200,true,.35,250,20,7).triggered,".75 inclusive upper limit");
    mask.col(480).setTo(255);
    require(!ORBextractor::PlanCompensation(mask,200,true,.35,250,20,7).triggered,"Above .75 must not trigger");
    mask.setTo(0);mask.colRange(0,192).setTo(255);
    safe=ORBextractor::CompensationMask(mask,14);
    extractor.ExtractCompensate(gray,safe,metric_depth,extra,desc,380,12,7);
    require(!extra.empty(),"Safe static region should compensate");
    for(const auto& key:extra) require(key.pt.x>=206 && key.octave<=1,"Fixed margin / low-level extraction");
    cv::Mat patch(9,9,CV_32F,cv::Scalar(2));
    require(ORBextractor::CompensationDepthSafe(patch,4,4),"Continuous patch accepted");
    patch.at<float>(4,5)=2.15f;
    require(ORBextractor::CompensationDepthSafe(patch,4,4),".15m depth boundary accepted");
    patch.at<float>(4,5)=2.16f;
    require(!ORBextractor::CompensationDepthSafe(patch,4,4),"Depth jump rejected");
    patch.setTo(2);for(int y=2;y<4;++y) for(int x=2;x<5;++x) patch.at<float>(y,x)=0;
    require(!ORBextractor::CompensationDepthSafe(patch,4,4),"19/25 valid samples rejected");
    patch.at<float>(2,2)=2;
    require(ORBextractor::CompensationDepthSafe(patch,4,4),"20/25 valid samples accepted");
    safe.setTo(255);metric_depth.setTo(std::numeric_limits<float>::quiet_NaN());
    metric_depth.colRange(0,160).setTo(.2f);metric_depth.colRange(480,640).setTo(6.f);
    metric_depth.colRange(160,320).setTo(.199f);metric_depth.colRange(320,400).setTo(6.01f);
    extractor.ExtractCompensate(gray,safe,metric_depth,extra,desc,380,12,7);
    require(!extra.empty() && extra.size()<=380,"Depth filtered 380 budget");
    for(const auto& key:extra) {
        const float depth=metric_depth.at<float>(int(key.pt.y),int(key.pt.x));
        require(std::isfinite(depth) && depth>=.2f && depth<=6.f,"Invalid depth entered compensation");
    }
    metric_depth.setTo(0);extractor.ExtractCompensate(gray,safe,metric_depth,extra,desc,380,12,7);
    require(extra.empty() && desc.empty(),"No-valid-depth frame produced additions");
    std::cout<<"Tiered triggers, 380 target, FAST 12/7, depth continuity, fixed 14px margin, normal-path isolation PASS\n";
    return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
