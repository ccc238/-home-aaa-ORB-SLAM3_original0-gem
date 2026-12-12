#pragma once
#include <opencv2/core.hpp>
#include <cstdint>
#include <vector>

namespace ORB_SLAM3 {
struct SegObject {
    int class_id;
    float confidence;
    cv::Rect bbox;
    cv::Mat mask; // Original image size, CV_8UC1, values 0/255.
    bool is_prior_dynamic;
};

struct SemanticResult {
    bool valid = false;
    uint64_t frame_id = 0; // Monotonic submission ID, independent of Atlas resets.
    double timestamp = 0;
    bool inferred = false;
    double elapsed_ms = 0;
    cv::Mat bgr; // Image belonging to frame_id, including in asynchronous mode.
    cv::Mat dynamic_mask;
    std::vector<SegObject> objects;
    SemanticResult Clone() const;
};
cv::Mat DrawSegmentationOverlay(const cv::Mat& bgr, const std::vector<SegObject>& objects);
} // namespace ORB_SLAM3
