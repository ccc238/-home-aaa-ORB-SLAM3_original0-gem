#include "System.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

int main(int argc,char** argv) {
    if(argc<6 || argc>8) {
        std::cerr << "Usage: test_semantic_rgbd vocabulary settings sequence association output_dir [max_frames=0] [viewer=0]\n";
        return 1;
    }
    try {
        cv::setNumThreads(1);
        const int limit=argc>6?std::stoi(argv[6]):0;
        const bool viewer=argc>7 && std::stoi(argv[7])!=0;
        cv::FileStorage config(argv[2],cv::FileStorage::READ);
        if(!config.isOpened()) throw std::runtime_error("Cannot open settings");
        const bool rgb=(int)config["Camera.RGB"]!=0;
        const bool enabled=!config["Dynamic.EnableSemantic"].empty() && (int)config["Dynamic.EnableSemantic"]!=0;
        const bool sync=config["Dynamic.SyncSemantic"].empty() || (int)config["Dynamic.SyncSemantic"]!=0;
        std::ifstream association(argv[4]);
        if(!association) throw std::runtime_error("Cannot open association");
        std::ofstream csv(std::string(argv[5])+"/frames.csv");
        if(!csv) throw std::runtime_error("Create output_dir before running");
        csv << "input_id,timestamp,tracking_state,semantic_frame_id,semantic_timestamp,inferred,semantic_ms,objects,dynamic_pixels\n";
        ORB_SLAM3::System slam(argv[1],argv[2],ORB_SLAM3::System::RGBD,viewer);
        bool saved_inference=false,saved_flow=false;
        uint64_t last_visual=0;
        int frames=0;
        std::string line;
        const auto start=std::chrono::steady_clock::now();
        while(std::getline(association,line) && (limit==0 || frames<limit)) {
            if(line.empty() || line[0]=='#') continue;
            double stamp,depth_stamp; std::string color_path,depth_path;
            std::istringstream row(line);
            if(!(row>>stamp>>color_path>>depth_stamp>>depth_path) || !std::isfinite(stamp))
                throw std::runtime_error("Malformed association");
            cv::Mat bgr=cv::imread(std::string(argv[3])+"/"+color_path,cv::IMREAD_COLOR);
            cv::Mat depth=cv::imread(std::string(argv[3])+"/"+depth_path,cv::IMREAD_UNCHANGED);
            if(bgr.empty() || depth.empty()) throw std::runtime_error("Cannot read RGB/depth frame");
            cv::Mat input;
            if(rgb) cv::cvtColor(bgr,input,cv::COLOR_BGR2RGB); else input=bgr;
            const auto before=std::chrono::steady_clock::now();
            slam.TrackRGBD(input,depth,stamp,{},color_path);
            auto result=slam.GetSemanticResult();
            if(enabled && sync && (!result.valid || result.frame_id!=static_cast<uint64_t>(frames) || result.timestamp!=stamp))
                throw std::runtime_error("Synchronous semantics not aligned with input frame");
            if(result.valid && result.frame_id>static_cast<uint64_t>(frames))
                throw std::runtime_error("Future semantics returned for current frame");
            csv << frames << ',' << std::setprecision(16) << stamp << ',' << slam.GetTrackingState() << ',';
            if(result.valid) {
                csv << result.frame_id << ',' << result.timestamp << ',' << result.inferred << ','
                    << result.elapsed_ms << ',' << result.objects.size() << ',' << cv::countNonZero(result.dynamic_mask);
                const bool save=(result.inferred && !saved_inference) || (!result.inferred && !saved_flow) ||
                                (result.frame_id!=last_visual && result.frame_id%100==0);
                if(save) {
                    cv::Mat visual=ORB_SLAM3::DrawSegmentationOverlay(result.bgr,result.objects);
                    cv::putText(visual,"source " + std::to_string(result.frame_id) + (result.inferred?" YOLO":" optical flow"),
                                cv::Point(5,20),cv::FONT_HERSHEY_SIMPLEX,0.55,cv::Scalar(255,255,255),1);
                    const std::string path=std::string(argv[5])+"/semantic_"+(result.inferred?"infer_":"flow_")+std::to_string(result.frame_id)+".png";
                    if(!cv::imwrite(path,visual)) throw std::runtime_error("Cannot write debug image");
                    if(result.inferred) saved_inference=true; else saved_flow=true;
                    last_visual=result.frame_id;
                }
            } else csv << ",,,,,";
            csv << '\n';
            ++frames;
            if(frames%100==0) std::cout << "Processed RGB-D frames: " << frames << std::endl;
            if(!sync) std::this_thread::sleep_until(before+std::chrono::milliseconds(33));
        }
        slam.Shutdown();
        const auto stats=slam.GetSemanticStats();
        const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if(enabled && (stats.submitted!=static_cast<uint64_t>(frames) || stats.failed || stats.max_pending>2 ||
                       stats.submitted!=stats.processed+stats.dropped))
            throw std::runtime_error("Worker accounting/shutdown failure");
        if(enabled && sync && (stats.dropped || stats.processed!=stats.submitted || !saved_inference || !saved_flow))
            throw std::runtime_error("Sync run did not exercise both inference and propagation");
        if(!enabled && stats.submitted) throw std::runtime_error("Disabled semantics submitted work");
        std::ofstream summary(std::string(argv[5])+"/summary.txt");
        std::ostringstream text;
        text << "frames=" << frames << " elapsed_seconds=" << seconds << "\nsubmitted=" << stats.submitted
             << " processed=" << stats.processed << " dropped=" << stats.dropped << " failed=" << stats.failed
             << " inferences=" << stats.inferences << " propagations=" << stats.propagations
             << " max_pending=" << stats.max_pending << "\nShutdown returned; worker joined. PASS\n";
        summary << text.str(); std::cout << text.str();
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << std::endl; return 2;
    }
}
