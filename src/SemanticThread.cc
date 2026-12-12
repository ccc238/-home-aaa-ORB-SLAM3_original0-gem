#include "SemanticThread.h"
#include "YoloSegORT.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace ORB_SLAM3 {
namespace {
std::exception_ptr Cancelled(const char* reason) {
    return std::make_exception_ptr(std::runtime_error(reason));
}
float Median(std::vector<float>& values) {
    auto mid = values.begin() + values.size()/2;
    std::nth_element(values.begin(), mid, values.end());
    const float high = *mid;
    return values.size()%2 ? high : (high + *std::max_element(values.begin(), mid))/2;
}
}
SemanticThread::SemanticThread(const Config& config) : config_(config), model_(new YoloSegORT) {
    if (config.seg_interval < 1 || config.num_threads < 1)
        throw std::invalid_argument("Semantic interval and thread count must be positive");
    if (!model_->Init(config.model_path, 0.45f, 0.45f, config.num_threads))
        throw std::runtime_error("Cannot initialize semantic model: " + config.model_path);
    worker_ = std::thread(&SemanticThread::Run, this);
}
SemanticThread::~SemanticThread() { Stop(); }

std::future<SemanticResult> SemanticThread::Submit(const cv::Mat& bgr, uint64_t id,
                                                  double timestamp, bool force) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || !std::isfinite(timestamp))
        throw std::invalid_argument("SemanticThread expects CV_8UC3 BGR and a finite timestamp");
    std::unique_ptr<Request> request(new Request);
    request->image = bgr.clone(); request->id = id;
    request->timestamp = timestamp; request->force = force;
    auto future = request->promise.get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        if (stopping_) throw std::runtime_error("SemanticThread is stopped");
        if (inputs_.size() == 2) {
            // A keyframe request must still refresh the model if its original input is dropped.
            request->force = request->force || inputs_.front()->force;
            inputs_.front()->promise.set_exception(Cancelled("Semantic frame dropped: queue full"));
            inputs_.pop_front(); ++stats_.dropped;
        }
        inputs_.push_back(std::move(request)); ++stats_.submitted;
        stats_.max_pending = std::max(stats_.max_pending, inputs_.size());
    }
    ready_.notify_one();
    return future;
}
SemanticResult SemanticThread::GetLatest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failure_) std::rethrow_exception(failure_);
    return outputs_.empty() ? SemanticResult() : outputs_.back().Clone();
}
SemanticThread::Stats SemanticThread::GetStats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}
void SemanticThread::Stop() {
    std::lock_guard<std::mutex> join_lock(stop_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        for (auto& request : inputs_) {
            request->promise.set_exception(Cancelled("Semantic thread stopped"));
            ++stats_.dropped;
        }
        inputs_.clear();
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
}

cv::Mat SemanticThread::PropagateMaskOpticalFlow(const cv::Mat& prev, const cv::Mat& curr,
                                                const cv::Mat& mask) {
    if (prev.empty() || prev.type() != CV_8UC1 || curr.type() != CV_8UC1 ||
        prev.size() != curr.size() || mask.size() != prev.size() || mask.type() != CV_8UC1)
        throw std::invalid_argument("Optical flow expects equal-size grayscale images and CV_8UC1 mask");
    cv::Mat labels, stats, centers;
    const int regions = cv::connectedComponentsWithStats(mask, labels, stats, centers, 8, CV_32S);
    cv::Mat result = cv::Mat::zeros(mask.size(), CV_8UC1);
    for (int region = 1; region < regions; ++region) {
        const cv::Rect box(stats.at<int>(region, cv::CC_STAT_LEFT), stats.at<int>(region, cv::CC_STAT_TOP),
                           stats.at<int>(region, cv::CC_STAT_WIDTH), stats.at<int>(region, cv::CC_STAT_HEIGHT));
        std::vector<cv::Point2f> points;
        for (int y = box.y + 3; y < box.y + box.height; y += 12)
            for (int x = box.x + 3; x < box.x + box.width; x += 12)
                if (labels.at<int>(y,x) == region) points.emplace_back(x,y);
        cv::Mat component = labels == region;
        cv::Mat moved;
        std::vector<float> dx, dy;
        if (points.size() >= 4) {
            std::vector<cv::Point2f> forward, backward;
            std::vector<uchar> good, back_good;
            std::vector<float> error, back_error;
            cv::calcOpticalFlowPyrLK(prev, curr, points, forward, good, error, cv::Size(21,21), 3);
            cv::calcOpticalFlowPyrLK(curr, prev, forward, backward, back_good, back_error, cv::Size(21,21), 3);
            for (size_t i = 0; i < points.size(); ++i) {
                if (good[i] && back_good[i] && error[i] <= 30 &&
                    std::isfinite(forward[i].x) && std::isfinite(forward[i].y) &&
                    forward[i].x >= 0 && forward[i].x < curr.cols &&
                    forward[i].y >= 0 && forward[i].y < curr.rows &&
                    cv::norm(backward[i] - points[i]) <= 1.5) {
                    dx.push_back(forward[i].x - points[i].x);
                    dy.push_back(forward[i].y - points[i].y);
                }
            }
        }
        if (dx.size() >= 4) {
            const cv::Mat affine = (cv::Mat_<double>(2,3) << 1,0,Median(dx),0,1,Median(dy));
            cv::warpAffine(component, moved, affine, mask.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
        } else moved = component;
        cv::bitwise_or(result, moved, result);
    }
    cv::dilate(result, result, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3)));
    return result;
}

void SemanticThread::Run() {
    cv::Mat previous_gray;
    std::vector<SegObject> previous_objects;
    uint64_t previous_id = 0;
    int propagated_since_inference = 0;
    double previous_time = 0;
    while (true) {
        std::unique_ptr<Request> request;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return stopping_ || !inputs_.empty(); });
            if (stopping_) return;
            request = std::move(inputs_.front()); inputs_.pop_front();
        }
        try {
            const auto start = std::chrono::steady_clock::now();
            SemanticResult result;
            result.valid = true; result.frame_id = request->id;
            result.timestamp = request->timestamp; result.bgr = request->image;
            cv::Mat gray;
            cv::cvtColor(result.bgr, gray, cv::COLOR_BGR2GRAY);
            result.inferred = previous_gray.empty() || previous_gray.size() != gray.size() || request->force ||
                              request->id <= previous_id || request->timestamp <= previous_time ||
                              request->timestamp - previous_time > 0.5 ||
                              propagated_since_inference >= config_.seg_interval - 1;
            if (result.inferred) {
                result.objects = model_->Infer(result.bgr);
                propagated_since_inference = 0;
            } else {
                ++propagated_since_inference;
                for (const auto& old : previous_objects) {
                    SegObject object = old;
                    object.mask = PropagateMaskOpticalFlow(previous_gray, gray, old.mask);
                    object.bbox = cv::boundingRect(object.mask);
                    if (!object.bbox.empty()) result.objects.push_back(std::move(object));
                }
            }
            result.dynamic_mask = cv::Mat::zeros(gray.size(), CV_8UC1);
            previous_objects = result.objects;
            for (size_t i = 0; i < result.objects.size(); ++i) {
                previous_objects[i].mask = result.objects[i].mask.clone();
                if (result.objects[i].is_prior_dynamic)
                    cv::bitwise_or(result.dynamic_mask, result.objects[i].mask, result.dynamic_mask);
            }
            previous_gray = gray; previous_id = request->id; previous_time = request->timestamp;
            result.elapsed_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.processed;
                if (result.inferred) ++stats_.inferences; else ++stats_.propagations;
                if (outputs_.size() == 2) outputs_.pop_front();
                outputs_.push_back(result.Clone());
            }
            request->promise.set_value(std::move(result));
        } catch (...) {
            const auto error = std::current_exception();
            request->promise.set_exception(error);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                failure_ = error; stopping_ = true; ++stats_.failed;
                for (auto& pending : inputs_) { pending->promise.set_exception(error); ++stats_.dropped; }
                inputs_.clear();
            }
            ready_.notify_all();
            return;
        }
    }
}
} // namespace ORB_SLAM3
