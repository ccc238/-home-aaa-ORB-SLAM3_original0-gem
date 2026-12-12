#include "ORBextractor.h"
#include <iostream>
#include <stdexcept>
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
    require(!ORBextractor::PlanCompensation(mask,0,false,0.35,250,20,7).triggered,"Disabled must not trigger");
    mask.setTo(0);
    require(ORBextractor::PlanCompensation(mask,249,true,0.35,250,20,7).triggered,"Static count trigger");
    mask.setTo(255);p=ORBextractor::PlanCompensation(mask,0,true,0.35,250,20,7);
    require(p.ratio==1 && p.ini==5 && p.min==3,"FAST floors 5/3");
    mask.setTo(0);mask.colRange(0,192).setTo(255);
    p=ORBextractor::PlanCompensation(mask,0,true,0.35,250,20,7);
    require(p.ini==14 && p.min==4,"FAST formula floor");
    cv::Mat gray(mask.size(),CV_8U);cv::RNG rng(53);rng.fill(gray,cv::RNG::UNIFORM,0,256);
    ORBextractor extractor(400,1.2,8,20,7);
    std::vector<cv::KeyPoint> normal_before,normal_after,extra;
    cv::Mat desc_before,desc_after,desc;
    std::vector<int> overlap{0,0};
    extractor(gray,cv::Mat(),normal_before,desc_before,overlap);
    cv::Mat safe;cv::bitwise_not(mask,safe);
    extractor.ExtractCompensate(gray,safe,extra,desc,250,p.ini,p.min,normal_before);
    std::cout<<"extra="<<extra.size()<<" rows="<<desc.rows<<" cols="<<desc.cols<<std::endl;
    require(extra.size()>30 && extra.size()<=250 && desc.rows==int(extra.size()) && desc.cols==32,"Compensation descriptors/budget");
    for(const auto& key:extra) {
        require(mask.at<uchar>(cvRound(key.pt.y),cvRound(key.pt.x))==0,"Compensation entered dynamic mask");
        for(const auto& original:normal_before) require(cv::norm(key.pt-original.pt)>4,"Duplicate original feature");
    }
    extractor(gray,cv::Mat(),normal_after,desc_after,overlap);
    require(normal_before.size()==normal_after.size() && cv::norm(desc_before,desc_after,cv::NORM_INF)==0,"Normal extraction changed");
    for(size_t i=0;i<normal_before.size();++i) require(normal_before[i].pt==normal_after[i].pt,"Normal keypoint changed");
    safe.setTo(0);extractor.ExtractCompensate(gray,safe,extra,desc,250,5,3);
    require(extra.empty() && desc.empty(),"All-dynamic frame produced static features");
    std::cout<<"Occlusion ratio, strict trigger, FAST floors, static-only extraction, budget and normal-path isolation PASS\n";
    return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
