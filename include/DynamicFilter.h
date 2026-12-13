#ifndef ORB_SLAM3_DYNAMIC_FILTER_H
#define ORB_SLAM3_DYNAMIC_FILTER_H
#include "SegObject.h"
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <limits>
#include <deque>

namespace ORB_SLAM3 {
// Mathematics: orb_slam3公式.md, sections 2.1--2.3. All depths are metres.
class DynamicFilter {
public:
    struct Config {
        bool enable_cluster=false, enable_recovery=false;
        int ref_frame_stride=5, min_rec_ref_age=4;
        double fallback_pnp_inlier_ratio=0.40;
        bool enable_depth_grow=true;
        int depth_grow_downsample=4, depth_grow_max_radius=80;
        double scene_flow_th=0.08, depth_th=0.10, static_th=0.03;
        double max_pre_ref_rot_deg=3.0, max_pre_ref_trans_m=0.12, max_ref_trans_m=0.18;
        double max_unknown_mask_ratio=0.35, unknown_instance_merge_ratio=0.30;
        double max_ref_rot_deg=4.0, max_grow_rot_deg=4.0, max_rec_rot_deg=3.0;
    };
    struct Result {
        cv::Mat final_mask, unknown_mask;
        std::vector<bool> dynamic;
        cv::Matx44d Tcr=cv::Matx44d::eye(); // reference camera -> current camera
        uint64_t frame_id=0, reference_frame_id=0;
        int reference_age=0, growth_pixels=0;
        double reference_dt=0, initial_pnp_inlier_ratio=0;
        double reference_rotation_deg=std::numeric_limits<double>::quiet_NaN(), pnp_inlier_ratio=0;
        double pre_reference_rotation_deg=std::numeric_limits<double>::quiet_NaN(), pre_reference_translation_m=std::numeric_limits<double>::quiet_NaN();
        double reference_translation_m=std::numeric_limits<double>::quiet_NaN(), unknown_mask_ratio=0;
        int pre_reference_age=0, unknown_pixels_before_guard=0;
        bool reference_fallback=false, unknown_mask_guard_triggered=false;
        int reference_trials=0, pnp_candidates=0, disocclusion_skipped=0;
        bool depth_grow_allowed=false, recovery_allowed=false;
        struct InstanceMotion {
            int class_id=0, valid_matches=0;
            cv::Rect bbox;
            double median_e3d=std::numeric_limits<double>::quiet_NaN();
            bool recovered=false;
        };
        std::vector<InstanceMotion> instance_motion;
        bool pose_valid=false;
        int pose_inliers=0, valid_matches=0, recovered_objects=0, recovered_features=0;
        int seed_cells=0, clusters=0;
        bool compensation_triggered=false;
        double occlusion_ratio=0, compensation_ms=0;
        // Observational only: frontend wall time and worker compute time (ms).
        double t_semantic_ms=0, t_semantic_compute_ms=0;
        double t_dynamic_filter_ms=0, t_total_track_ms=0;
        int static_before=0, static_after=0, compensated_features=0;
        int compensation_ini=0, compensation_min=0;
        int compensation_budget=0, compensation_margin=0, original_features=0;
        double compensation_weight=0.5;
        std::vector<float> compensated_depths;
    };
    explicit DynamicFilter(const Config& config);
    static bool ValidDepth(double d);
    static cv::Vec3d BackProject(const cv::Point2f& p,double d,const cv::Matx33d& K);
    static cv::Matx44d RelativePose(const cv::Matx44d& Tcw,const cv::Matx44d& Trw);
    static double SceneFlowResidual(const cv::Vec3d& Pr,const cv::Vec3d& Pc,const cv::Matx44d& Tcr);
    static bool DepthResidual(const cv::Vec3d& Pc,const cv::Matx44d& Tcr,
                              const cv::Matx33d& K,const cv::Mat& reference_depth,double& residual,
                              const cv::Mat& reference_prior=cv::Mat(),const cv::Mat& distortion=cv::Mat());
    static double RotationDegrees(const cv::Matx44d& Tcr);
    bool AllowDepthGrowth(double rotation_deg,double inlier_ratio) const;
    bool AllowRecovery(double rotation_deg,double inlier_ratio,int reference_age) const;
    bool NeedsFallback(bool pose_valid,int inliers,double ratio,double rotation_deg,double translation_m) const;
    static bool IsStatic(const std::vector<double>& residuals,double threshold=0.03);
    bool IsAnomaly(double e3d,double edepth) const;
    Result FilterDynamicKeyPoints(const cv::Mat& gray,const cv::Mat& depth,
        const std::vector<cv::KeyPoint>& keys,const std::vector<SegObject>& objects,
        const cv::Mat& K,const cv::Mat& distortion,double timestamp);
    // Raw registered metric depth and raw seed coordinates, with a fixed depth band.
    cv::Mat GrowDepthRegion(const cv::Mat& depth,const cv::Mat& prior,
        const std::vector<cv::Point2f>& abnormal_points) const;
    void RecordTrackedPose(double timestamp,const cv::Matx44d& Tcw,bool valid=true);
    size_t SelectReference() const;
    bool MergeInstance(int overlap,int area) const;
    bool GuardUnknownMask(Result& result,const cv::Mat& prior) const;
    void Reset();
private:
    Config config_;
    struct HistoryFrame {
        cv::Mat gray, depth, prior;
        cv::Matx44d Tcw=cv::Matx44d::eye();
        bool pose_valid=false;
        double timestamp=0;
        uint64_t id=0;
    };
    std::deque<HistoryFrame> history_;
    uint64_t next_frame_id_=0;
};
}
#endif
