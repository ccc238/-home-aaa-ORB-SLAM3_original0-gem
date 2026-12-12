#include "Frame.h"
#include "SemanticMask.h"
#include "Optimizer.h"
#include "StaticBoW.h"
#include "KeyFrame.h"
#include "KeyFrameDatabase.h"
#include "Map.h"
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
    Frame semOnly(frame),disabled(frame);
    SegObject prior,nonprior;prior.is_prior_dynamic=true;nonprior.is_prior_dynamic=false;
    prior.mask=cv::Mat(gray.size(),CV_8U,cv::Scalar(0));prior.mask.colRange(0,320).setTo(255);
    nonprior.mask=cv::Mat(gray.size(),CV_8U,cv::Scalar(255));
    semOnly.mvSegObjects={prior,nonprior};disabled.mvSegObjects=semOnly.mvSegObjects;
    ApplyPriorSemanticMask(disabled,gray.size(),false);
    if(!disabled.mvbDynamic.empty() || !disabled.mFinalDynMask.empty() || cv::norm(disabled.mDescriptors,frame.mDescriptors,cv::NORM_INF)!=0)
        throw std::runtime_error("Baseline semantic-mask branch changed native Frame");
    ApplyPriorSemanticMask(semOnly,gray.size(),true);
    int semanticRemoved=0;
    for(int i=0;i<semOnly.N;++i) {
        const bool expected=semOnly.mvKeys[i].pt.x<322;
        if(semOnly.IsDynamic(i)!=expected) throw std::runtime_error("A1 prior-only mask / morphology mismatch");
        semanticRemoved+=semOnly.IsDynamic(i);
    }
    if(semanticRemoved==0 || semanticRemoved==semOnly.N) throw std::runtime_error("A1 did not distinguish static features");
    semOnly.ComputeBoW();
    for(const auto& node:semOnly.mFeatVec) for(auto i:node.second)
        if(semOnly.IsDynamic(i)) throw std::runtime_error("A1 dynamic feature entered BoW");
    semOnly.mvSegObjects.clear();ApplyPriorSemanticMask(semOnly,gray.size(),true);
    if(cv::countNonZero(semOnly.mFinalDynMask) || std::count(semOnly.mvbDynamic.begin(),semOnly.mvbDynamic.end(),true))
        throw std::runtime_error("Empty A1 semantics retained stale mask");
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
    const int added=frame.AppendStaticRGBDFeatures(gray,depth,12,7);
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
    // Construct the real KeyFrame from a Frame whose BoW already includes extras.
    Map map;KeyFrameDatabase database(vocabulary);
    MapPoint temporary;
    frame.mvpMapPoints[old_n]=&temporary;
    KeyFrame keyframe(frame,&map,&database);keyframe.ComputeBoW();
    if(keyframe.GetMapPoint(old_n)!=nullptr) throw std::runtime_error("Temporary escort point leaked into KeyFrame");
    if(keyframe.mnOrigN!=old_n || keyframe.PoseInformationScale(old_n)!=.5f ||
       keyframe.PoseInformationScale(old_n-1)!=1) throw std::runtime_error("LocalBA compensation metadata lost");
    for(const auto& node:keyframe.mFeatVec) for(unsigned index:node.second)
        if(index>=unsigned(old_n)||keyframe.IsDynamic(index)) throw std::runtime_error("Compensation entered KeyFrame BoW");
    for(int i=0;i<frame.N;++i)
        if(frame.CanCreatePermanentMapPoint(i)!=(!frame.IsDynamic(i)&&i<old_n))
            throw std::runtime_error("Permanent MapPoint creation policy");
    MapPoint permanent(Eigen::Vector3f(0,0,2),&keyframe,&map);
    permanent.AddObservation(&keyframe,1);
    frame.mvpMapPoints[old_n]=&permanent;
    KeyFrame retained(frame,&map,&database);
    if(retained.GetMapPoint(old_n)!=&permanent) throw std::runtime_error("Existing permanent escort match was discarded");
    // The same production predicate gates UpdateLastFrame before depth sorting.
    // Native valid features remain eligible; every appended index is excluded.
    for(int i=0;i<frame.N;++i)
        if(frame.CanCreateTemporaryMapPoint(i)!=(!frame.IsDynamic(i)&&i<old_n))
            throw std::runtime_error("Temporary VO creation policy admitted compensation");
    Frame legacy(frame);legacy.mnOrigN=-1;
    if(!legacy.CanCreateTemporaryMapPoint(old_n)) throw std::runtime_error("Native temporary VO compatibility");
    frame.mvpMapPoints[old_n]=nullptr;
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
    // Exercise real LocalBA edges: biased escort observations must have less
    // influence at .5 than at 1, including both mono and stereo edge branches.
    for(bool stereo : {false,true}) {
        auto solveBA=[&](float weight) {
            Map localMap;KeyFrameDatabase db(vocabulary);
            Frame base(frame);base.N=40;base.mnOrigN=40;base.mvbDynamic.assign(40,false);
            base.mvpMapPoints.assign(40,nullptr);base.mvKeysUn.resize(40);base.mvKeys.resize(40);
            base.mvuRight.resize(40);base.mvDepth.assign(40,2.f);base.SetPose(Sophus::SE3f());
            std::vector<Eigen::Vector3f> xyz;
            for(int i=0;i<40;++i) {
                const float z=2.f+.15f*(i%3);
                xyz.emplace_back((i%8-3.5f)*.16f,(i/8-2.f)*.16f,z);
                const float u=500*xyz.back().x()/z+320,v=500*xyz.back().y()/z+240;
                base.mvKeysUn[i]=base.mvKeys[i]=cv::KeyPoint(u,v,8);
                base.mvuRight[i]=u-40/z; // Stereo anchor fixes monocular scale.
            }
            KeyFrame anchor(base,&localMap,&db);localMap.SetInitKFid(anchor.mnId);
            Frame biased(base);biased.mnOrigN=20;biased.mCompInfoWeight=weight;
            if(!stereo) biased.mvuRight.assign(40,-1);
            for(int i=20;i<40;++i) {biased.mvKeysUn[i].pt.x+=1; if(stereo) biased.mvuRight[i]+=1;}
            KeyFrame current(biased,&localMap,&db);current.AddConnection(&anchor,40);
            std::vector<std::unique_ptr<MapPoint>> points;
            for(int i=0;i<40;++i) {
                points.emplace_back(new MapPoint(xyz[i],&anchor,&localMap));
                auto* point=points.back().get();point->AddObservation(&anchor,i);point->AddObservation(&current,i);
                anchor.AddMapPoint(point,i);current.AddMapPoint(point,i);
            }
            int fixed=0,opt=0,nmp=0,edges=0;
            Optimizer::LocalBundleAdjustment(&current,nullptr,&localMap,fixed,opt,nmp,edges);
            if(fixed!=1 || edges!=80) throw std::runtime_error("LocalBA graph not exercised");
            const auto point=current.GetPose()*Eigen::Vector3f(0,0,2.5f);
            return std::abs(500*point.x()/point.z());
        };
        const float full=solveBA(1),half=solveBA(.5f);
        if(!(full>.1f && half<.95f*full)) throw std::runtime_error("LocalBA failed to downweight escort observations");
    }
    std::cout<<"BoW original-index mapping, Frame copy isolation, weighted mono/stereo pose optimizer PASS\n";return 0;
 } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
