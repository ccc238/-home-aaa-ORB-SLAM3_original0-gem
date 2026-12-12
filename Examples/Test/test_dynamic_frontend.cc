#include "Frame.h"
#include "Optimizer.h"
#include "StaticBoW.h"
#include "CameraModels/Pinhole.h"
#include <iostream>
#include <stdexcept>
#include <memory>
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
    if(frame.mnOrigN!=old_n || frame.PoseInformationScale(old_n-1)!=1 || frame.PoseInformationScale(old_n)!=.5f)
        throw std::runtime_error("Compensated information scale boundary");
    Frame weighted_copy(frame);
    if(weighted_copy.mnOrigN!=old_n || weighted_copy.PoseInformationScale(old_n)!=.5f)
        throw std::runtime_error("Frame copy lost compensation metadata");
    frame.ComputeBoW();
    for(const auto& node:frame.mFeatVec) for(unsigned int index:node.second)
        if(index>=unsigned(frame.N)||frame.IsDynamic(index)) throw std::runtime_error("Appended BoW invalid");
    // A biased compensated observation must influence the optimized pose less
    // at weight .5 than at weight 1, for both mono and virtual-stereo edges.
    for(bool stereo : {false,true}) {
        Frame synthetic(frame);synthetic.N=40;synthetic.mnOrigN=20;
        synthetic.mvKeysUn.resize(40);synthetic.mvuRight.resize(40);
        synthetic.mvbDynamic.assign(40,false);synthetic.mvbOutlier.assign(40,false);
        synthetic.mvpMapPoints.resize(40);
        std::vector<std::unique_ptr<MapPoint>> points;
        for(int i=0;i<40;++i) {
            const int j=i%20;const float z=2.0f+.15f*(j%3);
            const Eigen::Vector3f point((j%5-2)*.2f,(j/5-1.5f)*.2f,z);
            points.emplace_back(new MapPoint());points.back()->SetWorldPos(point);
            synthetic.mvpMapPoints[i]=points.back().get();
            const float u=500*point.x()/z+320+(i>=20?2:0);
            synthetic.mvKeysUn[i]=cv::KeyPoint(u,500*point.y()/z+240,8);
            synthetic.mvuRight[i]=stereo?u-40/z:-1;
        }
        auto solve=[&](float weight) {
            synthetic.SetPose(Sophus::SE3f());synthetic.mCompInfoWeight=weight;
            if(Optimizer::PoseOptimization(&synthetic)!=40) throw std::runtime_error("Synthetic weighted pose inliers");
            const Eigen::Vector3f transformed=synthetic.GetPose()*Eigen::Vector3f(0,0,2.5f);
            return std::abs(500*transformed.x()/transformed.z());
        };
        const float unweighted=solve(1),weighted=solve(.5f);
        if(!(unweighted>.5f && weighted<.9f*unweighted)) throw std::runtime_error("Pose optimizer failed to downweight compensated edges");
    }
    std::cout<<"BoW original-index mapping, Frame copy isolation, weighted mono/stereo pose optimizer PASS\n";return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
