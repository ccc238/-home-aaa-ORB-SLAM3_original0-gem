#include "SemanticThread.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace ORB_SLAM3;
void Check(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
SemanticResult Await(std::future<SemanticResult>& result) {
    Check(result.wait_for(std::chrono::seconds(20)) == std::future_status::ready, "Future timed out");
    return result.get();
}
int main(int argc, char** argv) {
    try {
        Check(argc == 3, "Usage: test_semantic_thread model.onnx image.png");
        cv::setNumThreads(1);
        cv::Mat gray(240,320,CV_8UC1); cv::RNG rng(42);
        rng.fill(gray, cv::RNG::UNIFORM, 0, 255);
        cv::GaussianBlur(gray, gray, cv::Size(3,3), 0.7);
        cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8UC1);
        mask(cv::Rect(30,40,80,90)).setTo(255); mask(cv::Rect(180,65,75,100)).setTo(255);
        const cv::Mat transform = (cv::Mat_<double>(2,3) << 1,0,7,0,1,-4);
        cv::Mat current, expected;
        cv::warpAffine(gray, current, transform, gray.size());
        cv::warpAffine(mask, expected, transform, mask.size(), cv::INTER_NEAREST);
        cv::dilate(expected, expected, cv::Mat::ones(3,3,CV_8U));
        cv::Mat moved = SemanticThread::PropagateMaskOpticalFlow(gray,current,mask);
        const double iou = double(cv::countNonZero(moved & expected))/cv::countNonZero(moved | expected);
        Check(iou > 0.90, "Known translation propagation inaccurate");
        cv::Mat blank = cv::Mat::zeros(gray.size(),CV_8UC1), dilated;
        cv::dilate(mask,dilated,cv::Mat::ones(3,3,CV_8U));
        Check(cv::countNonZero(SemanticThread::PropagateMaskOpticalFlow(blank,blank,mask) != dilated)==0,
              "Failed LK must retain previous mask and dilate");
        Check(cv::countNonZero(SemanticThread::PropagateMaskOpticalFlow(gray,current,blank))==0,
              "Empty mask must stay empty");
        bool invalid = false;
        try { SemanticThread::PropagateMaskOpticalFlow(gray,cv::Mat(),mask); }
        catch (const std::invalid_argument&) { invalid = true; }
        Check(invalid,"Invalid flow input accepted");
        std::cout << "PASS flow: known translation IoU=" << iou << ", failed LK fallback, empty/invalid masks\n";

        const cv::Mat image = cv::imread(argv[2]); Check(!image.empty(),"Missing test image");
        SemanticThread::Config config; config.model_path=argv[1]; config.seg_interval=3;
        SemanticThread worker(config);
        for (uint64_t id=0;id<8;++id) {
            auto future=worker.Submit(image,id,id/30.0,id==4);
            auto result=Await(future);
            Check(result.valid && result.frame_id==id,"Wrong synchronous result ID");
            Check(result.inferred == (id==0 || id==3 || id==4 || id==7),"Interval/keyframe schedule mismatch");
            Check(result.dynamic_mask.size()==image.size() && result.dynamic_mask.type()==CV_8UC1,"Bad union mask");
            for (const auto& object:result.objects) {
                Check(object.mask.size()==image.size() && object.mask.type()==CV_8UC1,"Bad instance mask");
                Check(cv::countNonZero((object.mask!=0)&(object.mask!=255))==0,"Nonbinary propagated mask");
            }
        }
        auto snapshot=worker.GetLatest(); snapshot.bgr.setTo(0); snapshot.dynamic_mask.setTo(0);
        Check(cv::norm(worker.GetLatest().bgr,image,cv::NORM_INF)==0,"Snapshot image aliases worker state");
        std::cout << "PASS sync: exact IDs, interval=3, forced refresh, independent snapshots\n";
        const auto previous_propagations=worker.GetStats().propagations;
        std::vector<std::future<SemanticResult>> burst;
        for (uint64_t id=8;id<88;++id) burst.push_back(worker.Submit(image,id,0.3+(id-8)*0.001,id==9));
        Check(Await(burst.back()).frame_id==87,"Latest asynchronous frame not processed");
        for(size_t i=0;i+1<burst.size();++i) {
            Check(burst[i].wait_for(std::chrono::seconds(1))==std::future_status::ready,"Dropped future unresolved");
            try { burst[i].get(); } catch(const std::runtime_error&) {}
        }
        auto stats=worker.GetStats();
        Check(stats.dropped>0 && stats.max_pending<=2 && stats.failed==0,"Queue bound/drop accounting failed");
        Check(stats.propagations>previous_propagations,"Dropped frame IDs starved optical flow");
        std::cout << "PASS async: dropped=" << stats.dropped << " max_pending=" << stats.max_pending << '\n';
        burst.clear();
        for(uint64_t id=88;id<108;++id) burst.push_back(worker.Submit(image,id,0.4+(id-88)*0.001));
        std::thread stop1([&]{worker.Stop();}), stop2([&]{worker.Stop();});
        stop1.join(); stop2.join(); worker.Stop();
        for(auto& f:burst) {
            Check(f.wait_for(std::chrono::seconds(1))==std::future_status::ready,"Stop left a pending waiter");
            try { f.get(); } catch(const std::runtime_error&) {}
        }
        stats=worker.GetStats();
        Check(stats.submitted==stats.processed+stats.dropped && stats.failed==0,"Unaccounted requests after Stop");
        invalid=false;
        try { worker.Submit(image,108,4.0); } catch(const std::runtime_error&) { invalid=true; }
        Check(invalid,"Stopped worker accepted input");
        { SemanticThread idle(config); } // Destructor must wake and join an idle worker.
        std::cout << "PASS shutdown: pending waiters resolved, concurrent/idempotent Stop, idle destructor\nALL PASS\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n'; return 1;
    }
}
