#include "YoloSegORT.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

namespace {
long RssKiB() {
    std::ifstream stat("/proc/self/statm");
    long total = 0, resident = 0;
    stat >> total >> resident;
    return resident * sysconf(_SC_PAGESIZE) / 1024;
}
void Validate(const std::vector<ORB_SLAM3::SegObject>& objects, cv::Size size) {
    const cv::Rect image_rect(0, 0, size.width, size.height);
    for (const auto& object : objects) {
        if (object.mask.type() != CV_8UC1 || object.mask.size() != size ||
            object.bbox.empty() || (object.bbox & image_rect) != object.bbox ||
            object.class_id < 0 || object.class_id >= 80 ||
            !std::isfinite(object.confidence) || object.confidence < 0.45f || object.confidence > 1)
            throw std::runtime_error("Invalid segmentation object");
        cv::Mat invalid = (object.mask != 0) & (object.mask != 255);
        if (cv::countNonZero(invalid)) throw std::runtime_error("Mask is not binary");
        const int inside = cv::countNonZero(object.mask(object.bbox));
        if (inside != cv::countNonZero(object.mask)) throw std::runtime_error("Mask outside bbox");
        if (object.is_prior_dynamic != (object.class_id == 0 ||
             (object.class_id >= 14 && object.class_id <= 23)))
            throw std::runtime_error("Incorrect prior dynamic class");
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 7) {
        std::cerr << "Usage: " << argv[0] << " model.onnx image [output.png] [threads=2] [iterations=20] [timing.csv]\n";
        return 1;
    }
    try {
        const std::string output = argc > 3 ? argv[3] : "test_seg_vis.png";
        const int threads = argc > 4 ? std::stoi(argv[4]) : 2;
        const int iterations = argc > 5 ? std::stoi(argv[5]) : 20;
        if (iterations < 1) throw std::runtime_error("iterations must be positive");
        cv::setNumThreads(1); // Do not oversubscribe the VM during mask postprocessing.
        cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot read input image");
        ORB_SLAM3::YoloSegORT model;
        if (!model.Init(argv[1], 0.45f, 0.45f, threads)) return 2;
        for (int i = 0; i < 3; ++i) Validate(model.Infer(image), image.size());
        const long rss_start = RssKiB();
        std::ofstream csv;
        if (argc > 6) {
            csv.open(argv[6]);
            if (!csv) throw std::runtime_error("Cannot open timing CSV");
            csv << "iteration,inference_ms,rss_kib,objects\n";
        }
        std::vector<double> timings;
        std::vector<ORB_SLAM3::SegObject> objects;
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            objects = model.Infer(image);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            Validate(objects, image.size());
            timings.push_back(ms);
            if (csv) csv << i << ',' << ms << ',' << RssKiB() << ',' << objects.size() << '\n';
        }
        const double mean = std::accumulate(timings.begin(), timings.end(), 0.0) / timings.size();
        double variance = 0;
        for (double t : timings) variance += (t - mean) * (t - mean);
        std::sort(timings.begin(), timings.end());
        std::cout << std::fixed << std::setprecision(3)
                  << "Warmup=3 iterations=" << iterations << " threads=" << threads << '\n'
                  << "Inference+postprocess ms: mean=" << mean << " stddev=" << std::sqrt(variance / timings.size())
                  << " min=" << timings.front() << " median=" << timings[timings.size()/2]
                  << " p95=" << timings[static_cast<size_t>(std::ceil(0.95 * timings.size())) - 1]
                  << " max=" << timings.back() << '\n'
                  << "RSS KiB: after_warmup=" << rss_start << " final=" << RssKiB() << '\n';
        cv::Mat visual = image.clone();
        for (const auto& object : objects) {
            const cv::Scalar color = object.is_prior_dynamic ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
            cv::Mat blended;
            cv::addWeighted(visual, 0.55, cv::Mat(image.size(), CV_8UC3, color), 0.45, 0, blended);
            blended.copyTo(visual, object.mask);
        }
        for (const auto& object : objects) {
            const cv::Scalar color = object.is_prior_dynamic ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
            cv::rectangle(visual, object.bbox, color, 2);
            const std::string label = "class " + std::to_string(object.class_id) + " " + cv::format("%.2f", object.confidence);
            cv::putText(visual, label, cv::Point(object.bbox.x, std::max(15, object.bbox.y - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
            std::cout << "class=" << object.class_id << " confidence=" << object.confidence
                      << " bbox=" << object.bbox << " mask_pixels=" << cv::countNonZero(object.mask)
                      << " dynamic=" << object.is_prior_dynamic << '\n';
        }
        if (!cv::imwrite(output, visual)) throw std::runtime_error("Cannot save visualization");
        std::cout << "Saved " << output << "; output invariants PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "test_yolo_ort: " << error.what() << '\n';
        return 3;
    }
}
