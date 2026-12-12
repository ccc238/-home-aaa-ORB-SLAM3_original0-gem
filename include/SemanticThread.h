#pragma once
#include "SegObject.h"
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace ORB_SLAM3 {
class YoloSegORT;

class SemanticThread {
public:
    struct Config {
        std::string model_path = "weights/yolo11s-seg.onnx";
        int num_threads = 2;
        int seg_interval = 3;
    };
    struct Stats {
        uint64_t submitted = 0, processed = 0, dropped = 0, failed = 0;
        uint64_t inferences = 0, propagations = 0;
        size_t max_pending = 0;
    };
    explicit SemanticThread(const Config& config);
    ~SemanticThread();
    SemanticThread(const SemanticThread&) = delete;
    SemanticThread& operator=(const SemanticThread&) = delete;

    // Input ownership is transferred by cloning. Pending queue is bounded at two.
    // Synchronous callers wait on the returned future for their exact frame.
    // Dropped/cancelled requests complete with an exception, never a hanging wait.
    std::future<SemanticResult> Submit(const cv::Mat& bgr, uint64_t frame_id,
                                      double timestamp, bool force_inference = false);
    SemanticResult GetLatest() const; // Deep copy; frame_id/bgr always correspond.
    Stats GetStats() const;
    void Stop(); // Cancel pending work, finish the current call and join; idempotent.

    static cv::Mat PropagateMaskOpticalFlow(const cv::Mat& prev_gray,
                                           const cv::Mat& curr_gray,
                                           const cv::Mat& prev_mask);
private:
    struct Request {
        cv::Mat image;
        uint64_t id;
        double timestamp;
        bool force;
        std::promise<SemanticResult> promise;
    };
    void Run();
    Config config_;
    std::unique_ptr<YoloSegORT> model_;
    mutable std::mutex mutex_;
    std::mutex stop_mutex_;
    std::condition_variable ready_;
    std::deque<std::unique_ptr<Request>> inputs_;
    std::deque<SemanticResult> outputs_;
    bool stopping_ = false;
    std::exception_ptr failure_;
    Stats stats_;
    std::thread worker_;
};
} // namespace ORB_SLAM3
