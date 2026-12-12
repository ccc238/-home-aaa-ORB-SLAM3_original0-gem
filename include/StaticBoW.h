#ifndef ORB_SLAM3_STATIC_BOW_H
#define ORB_SLAM3_STATIC_BOW_H
#include "ORBVocabulary.h"
namespace ORB_SLAM3 {
// DBoW2 numbers input descriptors consecutively. Restore ORIGINAL feature indices
// after removing dynamic descriptors so ORBmatcher and MapPoint indices agree.
inline void ComputeStaticBoW(ORBVocabulary* vocabulary,const cv::Mat& descriptors,
    const std::vector<bool>& dynamic,DBoW2::BowVector& bow,DBoW2::FeatureVector& features, int original_count=-1) {
    std::vector<cv::Mat> rows;std::vector<unsigned int> original;
    for(int i=0;i<descriptors.rows && (original_count<0 || i<original_count);++i) if(i>=int(dynamic.size())||!dynamic[i]) {
        rows.push_back(descriptors.row(i));original.push_back(i);
    }
    vocabulary->transform(rows,bow,features,4);
    for(auto& node:features) for(auto& index:node.second) index=original.at(index);
}
}
#endif
