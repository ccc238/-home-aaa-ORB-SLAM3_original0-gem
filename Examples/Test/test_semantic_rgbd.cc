#include "System.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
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
        const std::string prefix=config["Camera1.fx"].empty()?"Camera.":"Camera1.";
        auto parameter=[&](const char* key) {return (double)config[prefix+key];};
        cv::Mat visualK=(cv::Mat_<double>(3,3)<<parameter("fx"),0,parameter("cx"),0,parameter("fy"),parameter("cy"),0,0,1);
        cv::Mat visualDist=(cv::Mat_<double>(1,5)<<parameter("k1"),parameter("k2"),parameter("p1"),parameter("p2"),parameter("k3"));
        // Native RGB-D v1 settings leave Frame.mDistCoef zero: these "Un"
        // keypoints are already in input-image coordinates. Do not distort again.
        const bool raw_rgbd_coordinates=!config["File.version"].empty() && std::string(config["File.version"])=="1.0";
        if(raw_rgbd_coordinates) visualDist.setTo(0);
        const bool enabled=!config["Dynamic.EnableSemantic"].empty() && (int)config["Dynamic.EnableSemantic"]!=0;
        const bool sync=config["Dynamic.SyncSemantic"].empty() || (int)config["Dynamic.SyncSemantic"]!=0;
        std::ifstream association(argv[4]);
        if(!association) throw std::runtime_error("Cannot open association");
        std::ofstream csv(std::string(argv[5])+"/frames.csv");
        if(!csv) throw std::runtime_error("Create output_dir before running");
        csv << "input_id,timestamp,tracking_state,semantic_frame_id,semantic_timestamp,inferred,semantic_ms,objects,dynamic_pixels,static_inliers,filtered_features,recovered_objects,recovered_features,pose_valid,pose_inliers,valid_matches,seed_cells,unknown_clusters,unknown_pixels,geometry_frame_id,reference_frame_id,reference_age,reference_dt,growth_pixels,occlusion_ratio,compensation_triggered,static_before,static_after,compensated_features,compensation_ms,compensation_ini,compensation_min,compensation_budget,compensation_margin,compensation_weight,original_features,reference_rotation_deg,pnp_candidates,pnp_inlier_ratio,initial_pnp_inlier_ratio,reference_trials,depth_grow_allowed,recovery_allowed,disocclusion_skipped,pre_reference_age,pre_reference_rotation_deg,pre_reference_translation_m,reference_translation_m,reference_fallback,unknown_pixels_before_guard,unknown_mask_ratio,unknown_mask_guard_triggered\n";
        std::ofstream timing(std::string(argv[5])+"/timing_log.csv");
        timing << "frame_id,t_semantic_ms,t_semantic_compute_ms,t_dynamic_filter_ms,t_occlusion_comp_ms,t_total_track_ms,r_occ,n_static,inferred,tracking_state\n";
        ORB_SLAM3::System slam(argv[1],argv[2],ORB_SLAM3::System::RGBD,viewer);
        bool saved_inference=false,saved_flow=false;
        uint64_t last_visual=0;
        int frames=0,best_unknown=0;
        size_t mask_points_checked=0,mask_audit_reset_frames=0;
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
            const auto geometry=slam.GetDynamicResult();
            timing << frames << ',' << std::setprecision(12) << geometry.t_semantic_ms << ','
                << geometry.t_semantic_compute_ms << ',' << geometry.t_dynamic_filter_ms << ','
                << geometry.compensation_ms << ',' << geometry.t_total_track_ms << ','
                << geometry.occlusion_ratio << ',' << geometry.static_after << ',' << result.inferred
                << ',' << slam.GetTrackingState() << '\n';
            if(!std::isfinite(geometry.t_total_track_ms) || geometry.t_total_track_ms<=0 ||
               (!enabled && (geometry.t_semantic_ms!=0 || geometry.t_dynamic_filter_ms!=0 || geometry.compensation_ms!=0)))
                throw std::runtime_error("Invalid frontend timing / disabled-path work");
            if(geometry.compensated_depths.size()!=size_t(geometry.compensated_features))
                throw std::runtime_error("Compensation depth count mismatch");
            for(float d:geometry.compensated_depths) if(!std::isfinite(d)||d<.2f||d>6.f)
                throw std::runtime_error("Invalid compensated RGB-D depth");
            for(size_t i=geometry.original_features;i<geometry.dynamic.size();++i)
                if(geometry.dynamic[i]) throw std::runtime_error("Compensation point marked dynamic");
            if(raw_rgbd_coordinates && geometry.compensated_features>0) {
                const auto raw_keys=slam.GetTrackedKeyPointsUn();
                if(raw_keys.size()==geometry.dynamic.size()) {
                    for(size_t i=geometry.original_features;i<raw_keys.size();++i) {
                        const auto point=raw_keys[i].pt;
                        if(geometry.final_mask.at<uchar>(int(point.y),int(point.x)) ||
                           geometry.final_mask.at<uchar>(cvRound(point.y),cvRound(point.x)))
                            throw std::runtime_error("Compensation entered final dynamic mask");
                        ++mask_points_checked;
                    }
                } else ++mask_audit_reset_frames;
            }
            auto map_points=slam.GetTrackedMapPoints();
            int filtered=0;
            for(size_t i=0;i<geometry.dynamic.size();++i) if(geometry.dynamic[i]) {
                ++filtered;
                if(i<map_points.size() && map_points[i]) throw std::runtime_error("Dynamic feature retained a tracked MapPoint");
            }
            csv << ',' << slam.GetStaticInliers() << ',' << filtered << ',' << geometry.recovered_objects
                << ',' << geometry.recovered_features << ',' << geometry.pose_valid << ',' << geometry.pose_inliers
                << ',' << geometry.valid_matches << ',' << geometry.seed_cells << ',' << geometry.clusters
                << ',' << (geometry.unknown_mask.empty()?0:cv::countNonZero(geometry.unknown_mask))
                << ',' << geometry.frame_id << ',' << geometry.reference_frame_id << ',' << geometry.reference_age
                << ',' << geometry.reference_dt << ',' << geometry.growth_pixels
                << ',' << geometry.occlusion_ratio << ',' << geometry.compensation_triggered
                << ',' << geometry.static_before << ',' << geometry.static_after << ',' << geometry.compensated_features
                << ',' << geometry.compensation_ms << ',' << geometry.compensation_ini << ',' << geometry.compensation_min
                << ',' << geometry.compensation_budget << ',' << geometry.compensation_margin << ',' << geometry.compensation_weight
                << ',' << geometry.original_features << ',' << geometry.reference_rotation_deg << ',' << geometry.pnp_candidates
                << ',' << geometry.pnp_inlier_ratio << ',' << geometry.initial_pnp_inlier_ratio << ',' << geometry.reference_trials << ',' << geometry.depth_grow_allowed
                << ',' << geometry.recovery_allowed << ',' << geometry.disocclusion_skipped << ',' << geometry.pre_reference_age << ',' << geometry.pre_reference_rotation_deg
                << ',' << geometry.pre_reference_translation_m << ',' << geometry.reference_translation_m << ',' << geometry.reference_fallback
                << ',' << geometry.unknown_pixels_before_guard << ',' << geometry.unknown_mask_ratio << ',' << geometry.unknown_mask_guard_triggered << '\n';
            const int unknown_pixels=geometry.unknown_mask.empty()?0:cv::countNonZero(geometry.unknown_mask);
            const bool new_unknown_peak=unknown_pixels>best_unknown;
            best_unknown=std::max(best_unknown,unknown_pixels);
            if(!geometry.final_mask.empty() && (frames%50==0 || frames==322 || new_unknown_peak)) {
                cv::Mat visual=bgr.clone(),tint=bgr.clone();
                tint.setTo(cv::Scalar(0,0,255),geometry.final_mask);
                cv::addWeighted(visual,0.55,tint,0.45,0,visual);
                auto keys=slam.GetTrackedKeyPointsUn();
                // Feature flags address raw-image keypoints; render them in the same
                // raw coordinates as the final mask, including Bonn distortion.
                if(!keys.empty() && cv::norm(visualDist)>1e-10) {
                    std::vector<cv::Point3f> rays;
                    for(const auto& key:keys) rays.emplace_back((key.pt.x-visualK.at<double>(0,2))/visualK.at<double>(0,0),
                        (key.pt.y-visualK.at<double>(1,2))/visualK.at<double>(1,1),1);
                    std::vector<cv::Point2f> raw;
                    cv::projectPoints(rays,cv::Vec3d(0,0,0),cv::Vec3d(0,0,0),visualK,visualDist,raw);
                    for(size_t i=0;i<keys.size();++i) keys[i].pt=raw[i];
                }
                for(size_t i=0;i<keys.size();++i) cv::circle(visual,keys[i].pt,1,
                    i<geometry.dynamic.size()&&geometry.dynamic[i]?cv::Scalar(0,0,255):
                    ((geometry.compensated_features>0 && i>=size_t(geometry.original_features) && i<size_t(geometry.original_features+geometry.compensated_features))?cv::Scalar(255,255,0):cv::Scalar(0,255,0)),-1);
                std::ofstream features(std::string(argv[5])+"/features_"+std::to_string(frames)+".csv");
                features << std::setprecision(9);
                features << "index,raw_u,raw_v,dynamic,has_mappoint,compensated,depth_m,pose_info_weight\n";
                for(size_t i=0;i<keys.size();++i) features << i << ',' << keys[i].pt.x << ',' << keys[i].pt.y << ','
                    << (i<geometry.dynamic.size()&&geometry.dynamic[i]) << ',' << (i<map_points.size()&&map_points[i]!=nullptr)
                    << ',' << ((geometry.compensated_features>0 && i>=size_t(geometry.original_features) && i<size_t(geometry.original_features+geometry.compensated_features)))
                    << ',' << (i>=size_t(geometry.original_features) && i-size_t(geometry.original_features)<geometry.compensated_depths.size()?
                               geometry.compensated_depths[i-geometry.original_features]:-1.0f)
                    << ',' << ((geometry.compensated_features>0 && i>=size_t(geometry.original_features) && i<size_t(geometry.original_features+geometry.compensated_features))?geometry.compensation_weight:1.0) << '\n';
                std::ofstream instances(std::string(argv[5])+"/instances_"+std::to_string(frames)+".csv");
                instances << "class_id,x,y,width,height,valid_matches,median_e3d,recovered\n";
                for(const auto& object:geometry.instance_motion) instances << object.class_id << ',' << object.bbox.x << ',' << object.bbox.y
                    << ',' << object.bbox.width << ',' << object.bbox.height << ',' << object.valid_matches << ','
                    << object.median_e3d << ',' << object.recovered << '\n';
                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(geometry.unknown_mask.clone(),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
                cv::drawContours(visual,contours,-1,cv::Scalar(0,255,255),2);
                cv::rectangle(visual,cv::Rect(0,0,visual.cols,48),cv::Scalar(0,0,0),-1);
                cv::putText(visual,"frame "+std::to_string(frames)+" red: removed / green: retained",cv::Point(5,18),cv::FONT_HERSHEY_SIMPLEX,0.45,cv::Scalar(255,255,255),1);
                cv::putText(visual,"occ="+std::to_string(geometry.occlusion_ratio).substr(0,4)+" added="+std::to_string(geometry.compensated_features)+" inliers="+std::to_string(slam.GetStaticInliers()),cv::Point(5,38),cv::FONT_HERSHEY_SIMPLEX,0.45,cv::Scalar(255,255,255),1);
                cv::imwrite(std::string(argv[5])+"/dynamic_"+std::to_string(frames)+".png",visual);
                cv::imwrite(std::string(argv[5])+"/final_mask_"+std::to_string(frames)+".png",geometry.final_mask);
                cv::imwrite(std::string(argv[5])+"/unknown_mask_"+std::to_string(frames)+".png",geometry.unknown_mask);
            }
            ++frames;
            if(frames%100==0) std::cout << "Processed RGB-D frames: " << frames << std::endl;
            std::this_thread::sleep_until(before+std::chrono::milliseconds(33));
        }
        slam.Shutdown();
        slam.SaveTrajectoryTUM(std::string(argv[5])+"/CameraTrajectory.txt");
        slam.SaveKeyFrameTrajectoryTUM(std::string(argv[5])+"/KeyFrameTrajectory.txt");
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
             << " max_pending=" << stats.max_pending << "\nmask_points_checked=" << mask_points_checked
             << " mask_audit_reset_frames=" << mask_audit_reset_frames << "\nShutdown returned; worker joined. PASS\n";
        summary << text.str(); std::cout << text.str();
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << std::endl; return 2;
    }
}
