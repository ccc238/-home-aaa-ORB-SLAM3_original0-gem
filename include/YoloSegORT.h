#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

struct SegObject {
    int class_id;
    float confidence;
    cv::Rect bbox;
    cv::Mat mask; // Original image size, CV_8UC1, values 0 or 255.
    bool is_prior_dynamic;
};

// One instance belongs to one inference thread; Init/Infer are not concurrent.
class YoloSegORT {
public:
    YoloSegORT() = default;
    bool Init(const std::string& onnx_path, float conf_th = 0.45f,
              float nms_th = 0.45f, int num_threads = 4);
    // Throws std::exception on invalid input, an uninitialized session or model errors.
    std::vector<SegObject> Infer(const cv::Mat& bgr_img);

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "Yolo11SegORT"};
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_str_, output_names_str_;
    std::vector<const char*> input_names_, output_names_;
    int input_w_ = 640, input_h_ = 640;
    float conf_th_ = 0.45f, nms_th_ = 0.45f;
};

} // namespace ORB_SLAM3
