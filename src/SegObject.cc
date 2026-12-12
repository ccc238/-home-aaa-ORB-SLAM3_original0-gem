#include "SegObject.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace ORB_SLAM3 {
SemanticResult SemanticResult::Clone() const {
    SemanticResult copy = *this;
    copy.bgr = bgr.clone();
    copy.dynamic_mask = dynamic_mask.clone();
    for (auto& object : copy.objects) object.mask = object.mask.clone();
    return copy;
}
cv::Mat DrawSegmentationOverlay(const cv::Mat& bgr, const std::vector<SegObject>& objects) {
    if (bgr.empty()) return cv::Mat();
    cv::Mat visual = bgr.clone();
    if (visual.channels() == 1) cv::cvtColor(visual, visual, cv::COLOR_GRAY2BGR);
    for (const auto& object : objects) {
        if (object.mask.size() != visual.size() || object.mask.type() != CV_8UC1) continue;
        const cv::Scalar color = object.is_prior_dynamic ? cv::Scalar(0,0,255) : cv::Scalar(0,255,0);
        cv::Mat blended;
        cv::addWeighted(visual, 0.55, cv::Mat(visual.size(), CV_8UC3, color), 0.45, 0, blended);
        blended.copyTo(visual, object.mask);
    }
    for (const auto& object : objects) {
        const cv::Scalar color = object.is_prior_dynamic ? cv::Scalar(0,0,255) : cv::Scalar(0,255,0);
        cv::rectangle(visual, object.bbox, color, 2);
        cv::putText(visual, std::to_string(object.class_id) + cv::format(" %.2f", object.confidence),
                    cv::Point(object.bbox.x, std::max(15, object.bbox.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
    }
    return visual;
}
} // namespace ORB_SLAM3
