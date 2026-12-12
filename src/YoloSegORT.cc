#include "YoloSegORT.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

namespace ORB_SLAM3 {
namespace {
void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void PrintShape(const char* kind, const std::string& name,
                const std::vector<int64_t>& shape) {
    std::cout << kind << ' ' << name << ": [";
    for (size_t i = 0; i < shape.size(); ++i)
        std::cout << (i ? ", " : "") << shape[i];
    std::cout << "]\n";
}
} // namespace

bool YoloSegORT::Init(const std::string& path, float conf, float nms, int threads) {
    session_.reset();
    input_names_.clear(); output_names_.clear();
    input_names_str_.clear(); output_names_str_.clear();
    try {
        Require(std::isfinite(conf) && conf > 0 && conf <= 1 &&
                std::isfinite(nms) && nms >= 0 && nms <= 1 && threads > 0,
                "Invalid confidence/NMS threshold or thread count");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        std::unique_ptr<Ort::Session> session(new Ort::Session(env_, path.c_str(), options));
        Require(session->GetInputCount() == 1 && session->GetOutputCount() == 2,
                "Expected one image input and two raw YOLO segmentation outputs (no embedded NMS)");
        Ort::AllocatorWithDefaultOptions allocator;
        auto input_info = session->GetInputTypeInfo(0);
        auto input = input_info.GetTensorTypeAndShapeInfo();
        const auto shape = input.GetShape();
        Require(input.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                shape.size() == 4 && (shape[0] == 1 || shape[0] == -1) && shape[1] == 3,
                "Expected float32 NCHW input, batch 1, three channels");
        Require((shape[2] == -1 || (shape[2] > 0 && shape[2] <= 4096)) &&
                (shape[3] == -1 || (shape[3] > 0 && shape[3] <= 4096)),
                "Unsupported input image dimensions");
        input_h_ = shape[2] > 0 ? static_cast<int>(shape[2]) : 640;
        input_w_ = shape[3] > 0 ? static_cast<int>(shape[3]) : 640;
        input_names_str_.push_back(session->GetInputNameAllocated(0, allocator).get());
        PrintShape("IN", input_names_str_.back(), shape);
        bool detections = false, prototypes = false;
        for (size_t i = 0; i < 2; ++i) {
            output_names_str_.push_back(session->GetOutputNameAllocated(i, allocator).get());
            auto info = session->GetOutputTypeInfo(i);
            auto tensor = info.GetTensorTypeAndShapeInfo();
            auto dims = tensor.GetShape();
            Require(tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    "Expected float32 outputs");
            detections |= dims.size() == 3;
            prototypes |= dims.size() == 4;
            PrintShape("OUT", output_names_str_.back(), dims);
        }
        Require(detections && prototypes, "Expected rank-3 detections and rank-4 NCHW prototypes");
        for (const auto& name : input_names_str_) input_names_.push_back(name.c_str());
        for (const auto& name : output_names_str_) output_names_.push_back(name.c_str());
        conf_th_ = conf; nms_th_ = nms;
        session_ = std::move(session);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "YoloSegORT::Init: " << error.what() << '\n';
        return false;
    }
}

std::vector<SegObject> YoloSegORT::Infer(const cv::Mat& image) {
    Require(session_ != nullptr, "YoloSegORT is not initialized");
    Require(!image.empty() && image.type() == CV_8UC3, "Expected nonempty CV_8UC3 BGR image");
    const double scale = std::min(double(input_w_) / image.cols, double(input_h_) / image.rows);
    const int width = std::max(1, std::min(input_w_, int(std::round(image.cols * scale))));
    const int height = std::max(1, std::min(input_h_, int(std::round(image.rows * scale))));
    const int left = (input_w_ - width) / 2, top = (input_h_ - height) / 2;
    cv::Mat resized, padded(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::resize(image, resized, cv::Size(width, height));
    resized.copyTo(padded(cv::Rect(left, top, width, height)));
    // Use the actual rounded resize ratios to invert the transform precisely.
    const double sx = double(width) / image.cols, sy = double(height) / image.rows;
    const size_t plane = size_t(input_h_) * input_w_;
    std::vector<float> blob(3 * plane);
    for (int y = 0; y < input_h_; ++y) {
        const auto* row = padded.ptr<cv::Vec3b>(y);
        for (int x = 0; x < input_w_; ++x)
            for (int c = 0; c < 3; ++c)
                blob[c * plane + size_t(y) * input_w_ + x] = row[x][2 - c] / 255.0f;
    }
    const std::array<int64_t, 4> dims{{1, 3, input_h_, input_w_}};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, blob.data(), blob.size(), dims.data(), dims.size());
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names_.data(), &tensor, 1,
                                 output_names_.data(), output_names_.size());
    int det_index = -1, proto_index = -1;
    for (size_t i = 0; i < outputs.size(); ++i) {
        Require(outputs[i].IsTensor(), "Model returned a non-tensor output");
        auto info = outputs[i].GetTensorTypeAndShapeInfo();
        Require(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Expected float outputs");
        auto shape = info.GetShape();
        if (shape.size() == 3) det_index = static_cast<int>(i);
        if (shape.size() == 4) proto_index = static_cast<int>(i);
    }
    Require(det_index >= 0 && proto_index >= 0, "Invalid segmentation output ranks");
    const auto ds = outputs[det_index].GetTensorTypeAndShapeInfo().GetShape();
    const auto ps = outputs[proto_index].GetTensorTypeAndShapeInfo().GetShape();
    Require(ds[0] == 1 && ps[0] == 1 && ps[1] > 0 && ps[1] < 1024 &&
            ps[2] > 0 && ps[2] <= 4096 && ps[3] > 0 && ps[3] <= 4096,
            "Unsupported segmentation output dimensions");
    const int channels = static_cast<int>(ps[1]);
    const int features = 4 + 80 + channels; // Standard COCO export, no objectness channel.
    const bool channel_first = ds[1] == features;
    Require(channel_first || ds[2] == features, "Expected 4 + 80 COCO classes + mask coefficients");
    const int64_t count64 = channel_first ? ds[2] : ds[1];
    Require(count64 > 0 && count64 <= std::numeric_limits<int>::max(), "Invalid anchor count");
    const int count = static_cast<int>(count64);
    const float* data = outputs[det_index].GetTensorData<float>();
    auto at = [&](int anchor, int channel) {
        return channel_first ? data[size_t(channel) * count + anchor] : data[size_t(anchor) * features + channel];
    };
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classes, anchors;
    std::map<int, std::vector<int>> per_class;
    for (int i = 0; i < count; ++i) {
        float score = 0; int cls = -1;
        for (int c = 0; c < 80; ++c) {
            const float value = at(i, 4 + c);
            if (std::isfinite(value) && value > score) { score = value; cls = c; }
        }
        if (score < conf_th_) continue;
        const float cx = at(i, 0), cy = at(i, 1), w = at(i, 2), h = at(i, 3);
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) || w <= 0 || h <= 0) continue;
        auto clip = [](double v, int limit) { return std::max(0.0, std::min(double(limit), v)); };
        int x0 = int(std::floor(clip((double(cx) - w / 2.0 - left) / sx, image.cols)));
        int y0 = int(std::floor(clip((double(cy) - h / 2.0 - top) / sy, image.rows)));
        int x1 = int(std::ceil(clip((double(cx) + w / 2.0 - left) / sx, image.cols)));
        int y1 = int(std::ceil(clip((double(cy) + h / 2.0 - top) / sy, image.rows)));
        if (x1 <= x0 || y1 <= y0) continue;
        per_class[cls].push_back(static_cast<int>(boxes.size()));
        boxes.emplace_back(x0, y0, x1 - x0, y1 - y0);
        scores.push_back(score); classes.push_back(cls); anchors.push_back(i);
    }
    std::vector<int> kept;
    // Class-aware NMS preserves overlapping people/chairs of different classes.
    for (const auto& group : per_class) {
        std::vector<cv::Rect> b; std::vector<float> s; std::vector<int> local;
        for (int i : group.second) { b.push_back(boxes[i]); s.push_back(scores[i]); }
        cv::dnn::NMSBoxes(b, s, conf_th_, nms_th_, local);
        for (int i : local) kept.push_back(group.second[i]);
    }
    std::sort(kept.begin(), kept.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    const int ph = static_cast<int>(ps[2]), pw = static_cast<int>(ps[3]);
    // The tensor owns this storage until postprocessing completes.
    cv::Mat proto(channels, ph * pw, CV_32F,
                  const_cast<float*>(outputs[proto_index].GetTensorData<float>()));
    std::vector<SegObject> result;
    for (int i : kept) {
        cv::Mat coeff(1, channels, CV_32F);
        for (int c = 0; c < channels; ++c) coeff.at<float>(0, c) = at(anchors[i], 84 + c);
        cv::Mat logits = coeff * proto;
        cv::Mat prob = logits.reshape(1, ph);
        for (int y = 0; y < ph; ++y) {
            float* row = prob.ptr<float>(y);
            for (int x = 0; x < pw; ++x) row[x] = 1.0f / (1.0f + std::exp(-row[x]));
        }
        // Upsample before removing padding: also handles odd, non-stride-aligned borders.
        cv::Mat canvas, original, binary;
        cv::resize(prob, canvas, cv::Size(input_w_, input_h_), 0, 0, cv::INTER_LINEAR);
        cv::resize(canvas(cv::Rect(left, top, width, height)), original, image.size(), 0, 0, cv::INTER_LINEAR);
        cv::compare(original, 0.5, binary, cv::CMP_GT);
        SegObject object;
        object.class_id = classes[i]; object.confidence = scores[i]; object.bbox = boxes[i];
        object.is_prior_dynamic = classes[i] == 0 || (classes[i] >= 14 && classes[i] <= 23);
        object.mask = cv::Mat::zeros(image.size(), CV_8UC1);
        binary(object.bbox).copyTo(object.mask(object.bbox));
        result.push_back(std::move(object));
    }
    return result;
}
} // namespace ORB_SLAM3
