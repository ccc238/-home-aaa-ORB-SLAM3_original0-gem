#ifndef ORB_SLAM3_DYNAMIC_FILTER_H
#define ORB_SLAM3_DYNAMIC_FILTER_H
#include "SegObject.h"
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <limits>

namespace ORB_SLAM3 {
// Mathematics: orb_slam3公式.md, sections 2.1--2.3. All depths are metres.
class DynamicFilter {
public:
    struct Config {
        bool enable_cluster=false, enable_recovery=false;
        double scene_flow_th=0.08, depth_th=0.10, static_th=0.03;
    };
    struct Result {
        cv::Mat final_mask, unknown_mask;
        std::vector<bool> dynamic;
        cv::Matx44d Tcl=cv::Matx44d::eye(); // last camera -> current camera
        bool pose_valid=false;
        int pose_inliers=0, valid_matches=0, recovered_objects=0, recovered_features=0;
        int seed_cells=0, clusters=0;
    };
    explicit DynamicFilter(const Config& config): config_(config) {}
    static bool ValidDepth(double d);
    static cv::Vec3d BackProject(const cv::Point2f& p,double d,const cv::Matx33d& K);
    static cv::Matx44d RelativePose(const cv::Matx44d& Tcw,const cv::Matx44d& Tlw);
    static double SceneFlowResidual(const cv::Vec3d& Pl,const cv::Vec3d& Pc,const cv::Matx44d& Tcl);
    static bool DepthResidual(const cv::Vec3d& Pc,const cv::Matx44d& Tcl,
                              const cv::Matx33d& K,const cv::Mat& last_depth,double& residual);
    static bool IsStatic(const std::vector<double>& residuals,double threshold=0.03);
    bool IsAnomaly(double e3d,double edepth) const;
    Result FilterDynamicKeyPoints(const cv::Mat& gray,const cv::Mat& depth,
        const std::vector<cv::KeyPoint>& keys,const std::vector<SegObject>& objects,
        const cv::Mat& K,const cv::Mat& distortion,double timestamp,
        const cv::Matx44d& initial_Tcl=cv::Matx44d::eye());
    void Reset();
private:
    Config config_;
    cv::Mat last_gray_,last_depth_,last_prior_;
    double last_time_=0;
};
}
#endif
