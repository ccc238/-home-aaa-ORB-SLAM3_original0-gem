#ifndef ORB_SLAM3_SEMANTIC_MASK_H
#define ORB_SLAM3_SEMANTIC_MASK_H
#include "Frame.h"
#include <opencv2/imgproc.hpp>
namespace ORB_SLAM3 {
// A1-only path. No depth, history, pose estimation, recovery or clustering.
inline void ApplyPriorSemanticMask(Frame& frame,const cv::Size& image_size,bool enabled) {
    if(!enabled) return;
    frame.mFinalDynMask=cv::Mat::zeros(image_size,CV_8U);
    for(const auto& object:frame.mvSegObjects) if(object.is_prior_dynamic&&!object.mask.empty())
        cv::bitwise_or(frame.mFinalDynMask,object.mask,frame.mFinalDynMask);
    cv::dilate(frame.mFinalDynMask,frame.mFinalDynMask,
        cv::getStructuringElement(cv::MORPH_RECT,cv::Size(5,5)));
    frame.mvbDynamic.assign(frame.N,false);
    for(int i=0;i<frame.N;++i) {
        const auto p=frame.mvKeys[i].pt;
        if(std::isfinite(p.x)&&std::isfinite(p.y)&&p.x>=0&&p.y>=0&&p.x<frame.mFinalDynMask.cols&&p.y<frame.mFinalDynMask.rows)
            frame.mvbDynamic[i]=frame.mFinalDynMask.at<uchar>(int(p.y),int(p.x))!=0;
    }
}
}
#endif
