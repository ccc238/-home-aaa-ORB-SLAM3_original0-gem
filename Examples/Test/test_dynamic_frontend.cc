#include "Frame.h"
#include "Optimizer.h"
#include "StaticBoW.h"
#include "CameraModels/Pinhole.h"
#include <iostream>
#include <stdexcept>
using namespace ORB_SLAM3;
int main() {
 try {
    ORBVocabulary vocabulary(2,2,DBoW2::TF,DBoW2::L1_NORM);
    cv::Mat descriptors(24,32,CV_8U);cv::RNG rng(33);rng.fill(descriptors,cv::RNG::UNIFORM,0,256);
    std::vector<std::vector<cv::Mat>> training(3);
    for(int i=0;i<24;++i) training[i%3].push_back(descriptors.row(i));
    vocabulary.create(training);
    cv::Mat gray(480,640,CV_8U);rng.fill(gray,cv::RNG::UNIFORM,0,256);
    cv::Mat depth(480,640,CV_32F,cv::Scalar(2));
    cv::Mat K=(cv::Mat_<float>(3,3)<<500,0,320,0,500,240,0,0,1);
    cv::Mat distortion=cv::Mat::zeros(4,1,CV_32F);
    ORBextractor extractor(200,1.2,8,20,7);Pinhole camera(std::vector<float>{500,500,320,240});
    Frame frame(gray,depth,1.0,&extractor,&vocabulary,K,distortion,40,4,&camera);
    frame.mvbDynamic.resize(frame.N,false);
    int expected=frame.N;
    for(int i=0;i<frame.N;i+=3) {frame.mvbDynamic[i]=true;--expected;}
    frame.ComputeBoW();
    int count=0;
    for(const auto& node:frame.mFeatVec) for(unsigned int index:node.second) {
        if(index>=static_cast<unsigned int>(frame.N)||frame.IsDynamic(index)) throw std::runtime_error("BoW indices lost original mapping");
        ++count;
    }
    if(count!=expected) throw std::runtime_error("BoW retained wrong descriptor count");
    frame.mFinalDynMask=cv::Mat(8,8,CV_8U,cv::Scalar(255));
    Frame copy(frame);copy.mFinalDynMask.setTo(0);copy.mvbDynamic[0]=false;
    if(!frame.IsDynamic(0)||cv::countNonZero(frame.mFinalDynMask)!=64)
        throw std::runtime_error("Frame copy aliases filter state");
    frame.SetPose(Sophus::SE3f());
    if(Optimizer::PoseOptimization(&frame)!=0) throw std::runtime_error("Empty static optimizer should return zero");
    frame.mFinalDynMask=cv::Mat(gray.size(),CV_8U,cv::Scalar(0));
    frame.mFinalDynMask.colRange(0,320).setTo(255);
    frame.mvbDynamic.assign(frame.N,false);
    for(int i=0;i<frame.N;++i) frame.mvbDynamic[i]=frame.mvKeys[i].pt.x<320;
    const int old_n=frame.N;
    const cv::Mat original_descriptors=frame.mDescriptors.clone();
    const int added=frame.AppendStaticRGBDFeatures(gray,depth,10,3);
    if(added<=0 || frame.N!=old_n+added || frame.mDescriptors.rows!=frame.N ||
       frame.mvKeysUn.size()!=size_t(frame.N) || frame.mvuRight.size()!=size_t(frame.N) ||
       frame.mvDepth.size()!=size_t(frame.N) || frame.mvbDynamic.size()!=size_t(frame.N) ||
       frame.mvbOutlier.size()!=size_t(frame.N) || frame.mvpMapPoints.size()!=size_t(frame.N))
        throw std::runtime_error("Appended Frame arrays inconsistent");
    if(cv::norm(original_descriptors,frame.mDescriptors.rowRange(0,old_n),cv::NORM_INF)!=0)
        throw std::runtime_error("Original descriptor indices changed");
    for(int i=old_n;i<frame.N;++i) {
        if(frame.IsDynamic(i) || frame.mvKeys[i].pt.x<320 || frame.mvDepth[i]!=2 ||
           std::abs(frame.mvuRight[i]-(frame.mvKeysUn[i].pt.x-20))>1e-4)
            throw std::runtime_error("Appended RGB-D/static state invalid");
        const auto indices=frame.GetFeaturesInArea(frame.mvKeysUn[i].pt.x,frame.mvKeysUn[i].pt.y,1);
        if(std::count(indices.begin(),indices.end(),i)!=1) throw std::runtime_error("Appended point missing/duplicated in grid");
    }
    frame.ComputeBoW();
    for(const auto& node:frame.mFeatVec) for(unsigned int index:node.second)
        if(index>=unsigned(frame.N)||frame.IsDynamic(index)) throw std::runtime_error("Appended BoW invalid");
    std::cout<<"BoW original-index mapping, Frame copy isolation, empty optimizer PASS\n";return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
