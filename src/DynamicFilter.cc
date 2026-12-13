#include "DynamicFilter.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <queue>

namespace ORB_SLAM3 {
namespace {
const double invalid=std::numeric_limits<double>::quiet_NaN();
cv::Vec3d Transform(const cv::Matx44d& T,const cv::Vec3d& p) {
    return cv::Vec3d(T(0,0)*p[0]+T(0,1)*p[1]+T(0,2)*p[2]+T(0,3),
                     T(1,0)*p[0]+T(1,1)*p[1]+T(1,2)*p[2]+T(1,3),
                     T(2,0)*p[0]+T(2,1)*p[1]+T(2,2)*p[2]+T(2,3));
}
bool Inside(const cv::Point2f& p,const cv::Mat& m) {
    return std::isfinite(p.x)&&std::isfinite(p.y)&&p.x>=0&&p.y>=0&&p.x<m.cols&&p.y<m.rows;
}
double DepthAt(const cv::Mat& m,const cv::Point2f& p) {
    return Inside(p,m)?m.at<float>(int(p.y),int(p.x)):invalid;
}
bool MaskAt(const cv::Mat& m,const cv::Point2f& p) {
    return !m.empty()&&Inside(p,m)&&m.at<uchar>(int(p.y),int(p.x));
}
}
DynamicFilter::DynamicFilter(const Config& config): config_(config) {
    if(config_.ref_frame_stride<1 || config_.min_rec_ref_age<1 || config_.depth_grow_downsample<1 || config_.depth_grow_max_radius<1)
        throw std::invalid_argument("DynamicFilter stride, depth sampling and growth radius must be positive");
    for(double value:{config_.max_pre_ref_rot_deg,config_.max_ref_rot_deg,config_.max_grow_rot_deg,config_.max_rec_rot_deg})
        if(!std::isfinite(value)||value<=0||value>180) throw std::invalid_argument("DynamicFilter rotation limits must be in (0,180]");
    for(double value:{config_.max_pre_ref_trans_m,config_.max_ref_trans_m})
        if(!std::isfinite(value)||value<=0) throw std::invalid_argument("Invalid reference translation threshold");
    for(double value:{config_.max_unknown_mask_ratio,config_.unknown_instance_merge_ratio,config_.fallback_pnp_inlier_ratio})
        if(!std::isfinite(value)||value<=0||value>1) throw std::invalid_argument("Invalid dynamic mask ratio");
}
bool DynamicFilter::ValidDepth(double d) { return std::isfinite(d)&&d>=0.2&&d<=6.0; }
cv::Vec3d DynamicFilter::BackProject(const cv::Point2f& p,double d,const cv::Matx33d& K) {
    return cv::Vec3d((p.x-K(0,2))*d/K(0,0),(p.y-K(1,2))*d/K(1,1),d);
}
cv::Matx44d DynamicFilter::RelativePose(const cv::Matx44d& Tcw,const cv::Matx44d& Trw) {
    return Tcw*Trw.inv();
}
double DynamicFilter::SceneFlowResidual(const cv::Vec3d& Pr,const cv::Vec3d& Pc,const cv::Matx44d& Tcr) {
    return cv::norm(Pc-Transform(Tcr,Pr));
}
bool DynamicFilter::DepthResidual(const cv::Vec3d& Pc,const cv::Matx44d& Tcr,
    const cv::Matx33d& K,const cv::Mat& reference_depth,double& residual,
    const cv::Mat& reference_prior,const cv::Mat& distortion) {
    residual=invalid;
    // Exact inverse SE(3): Pr = Rcr^T (Pc - tcr), NOT Tcr * Pc.
    cv::Matx33d R(Tcr(0,0),Tcr(0,1),Tcr(0,2),Tcr(1,0),Tcr(1,1),Tcr(1,2),Tcr(2,0),Tcr(2,1),Tcr(2,2));
    const cv::Vec3d Pr=R.t()*(Pc-cv::Vec3d(Tcr(0,3),Tcr(1,3),Tcr(2,3)));
    if(!std::isfinite(Pr[2])||Pr[2]<=0) return false;
    const cv::Point2f p(K(0,0)*Pr[0]/Pr[2]+K(0,2),K(1,1)*Pr[1]/Pr[2]+K(1,2));
    cv::Point2f raw=p;
    if(!reference_prior.empty()&&!distortion.empty()&&cv::norm(distortion)>1e-10) {
        std::vector<cv::Point3d> point{cv::Point3d(Pr[0],Pr[1],Pr[2])};
        std::vector<cv::Point2d> pixel;
        cv::projectPoints(point,cv::Vec3d(0,0,0),cv::Vec3d(0,0,0),cv::Mat(K),distortion,pixel);
        raw=cv::Point2f(pixel[0]);
    }
    if(MaskAt(reference_prior,raw)) return false;
    const double d=DepthAt(reference_depth,p);
    if(!ValidDepth(d)) return false;
    residual=Pr[2]-d; return true;
}
double DynamicFilter::RotationDegrees(const cv::Matx44d& Tcr) {
    const double cosine=(Tcr(0,0)+Tcr(1,1)+Tcr(2,2)-1.0)*0.5;
    if(!std::isfinite(cosine)) return invalid;
    return std::acos(std::max(-1.0,std::min(1.0,cosine)))*180.0/CV_PI;
}
bool DynamicFilter::AllowDepthGrowth(double rotation,double ratio) const {
    return std::isfinite(rotation)&&std::isfinite(ratio)&&rotation<=config_.max_grow_rot_deg&&ratio>=0.50;
}
bool DynamicFilter::AllowRecovery(double rotation,double ratio,int age) const {
    return std::isfinite(rotation)&&std::isfinite(ratio)&&rotation<=config_.max_rec_rot_deg&&ratio>=0.60&&age>=config_.min_rec_ref_age;
}
bool DynamicFilter::NeedsFallback(bool valid,int inliers,double ratio,double rotation,double translation) const {
    return !valid||inliers<30||!std::isfinite(ratio)||ratio<config_.fallback_pnp_inlier_ratio||
        !std::isfinite(rotation)||rotation>config_.max_ref_rot_deg||
        !std::isfinite(translation)||translation>config_.max_ref_trans_m;
}
bool DynamicFilter::IsStatic(const std::vector<double>& residuals,double threshold) {
    std::vector<double> r;
    for(double v:residuals) if(std::isfinite(v)) r.push_back(v);
    if(r.size()<8) return false;
    std::sort(r.begin(),r.end());
    const size_t n=r.size();
    const double median=n%2?r[n/2]:0.5*(r[n/2-1]+r[n/2]);
    return median<threshold;
}
bool DynamicFilter::IsAnomaly(double a,double b) const {
    return (std::isfinite(a)&&a>config_.scene_flow_th)||(std::isfinite(b)&&b<-config_.depth_th);
}
void DynamicFilter::RecordTrackedPose(double timestamp,const cv::Matx44d& Tcw,bool valid) {
    if(history_.empty()||history_.back().timestamp!=timestamp) return;
    history_.back().pose_valid=valid&&cv::checkRange(cv::Mat(Tcw));
    if(history_.back().pose_valid) history_.back().Tcw=Tcw;
}
size_t DynamicFilter::SelectReference() const {
    if(history_.empty()) return 0;
    const size_t latest=history_.size()-1;
    if(!history_.back().pose_valid) return latest;
    for(size_t i=0;i<history_.size();++i) if(history_[i].pose_valid) {
        const auto T=RelativePose(history_.back().Tcw,history_[i].Tcw);
        if(RotationDegrees(T)<=config_.max_pre_ref_rot_deg &&
           cv::norm(cv::Vec3d(T(0,3),T(1,3),T(2,3)))<=config_.max_pre_ref_trans_m) return i;
    }
    return latest;
}
bool DynamicFilter::MergeInstance(int overlap,int area) const {
    return area>0&&overlap>config_.unknown_instance_merge_ratio*area;
}
bool DynamicFilter::GuardUnknownMask(Result& result,const cv::Mat& prior) const {
    result.unknown_pixels_before_guard=cv::countNonZero(result.unknown_mask);
    result.unknown_mask_ratio=double(result.unknown_pixels_before_guard)/result.unknown_mask.total();
    result.unknown_mask_guard_triggered=result.unknown_mask_ratio>config_.max_unknown_mask_ratio;
    if(result.unknown_mask_guard_triggered) {
        result.unknown_mask.setTo(0);result.final_mask=prior.clone();result.growth_pixels=0;
        result.recovered_objects=result.recovered_features=0;
        for(auto& instance:result.instance_motion) instance.recovered=false;
    }
    return result.unknown_mask_guard_triggered;
}
void DynamicFilter::Reset() { history_.clear(); next_frame_id_=0; }
cv::Mat DynamicFilter::GrowDepthRegion(const cv::Mat& depth,const cv::Mat& prior,
    const std::vector<cv::Point2f>& points) const {
    cv::Mat result=cv::Mat::zeros(depth.size(),CV_8U);
    if(points.empty()) return result;
    std::vector<double> depths;
    cv::Point2f center(0,0);
    for(const auto& p:points) { const double d=DepthAt(depth,p);if(ValidDepth(d)) depths.push_back(d); }
    if(depths.empty()) return result;
    std::sort(depths.begin(),depths.end());
    const size_t n=depths.size();
    const double seed_depth=n%2?depths[n/2]:0.5*(depths[n/2-1]+depths[n/2]);
    // All points belong to one 16x12 seed cell; use its fixed center.
    const int cell_x=std::min(15,int(points.front().x*16/depth.cols));
    const int cell_y=std::min(11,int(points.front().y*12/depth.rows));
    center=cv::Point2f((cell_x+0.5f)*depth.cols/16,(cell_y+0.5f)*depth.rows/12);
    const int step=config_.depth_grow_downsample;
    const int cols=(depth.cols+step-1)/step,rows=(depth.rows+step-1)/step;
    cv::Mat visited=cv::Mat::zeros(rows,cols,CV_8U);
    std::queue<cv::Point> queue;
    for(const auto& p:points) if(Inside(p,depth)) queue.emplace(int(p.x)/step,int(p.y)/step);
    while(!queue.empty()) {
        const cv::Point q=queue.front();queue.pop();
        if(q.x<0||q.y<0||q.x>=cols||q.y>=rows||visited.at<uchar>(q)) continue;
        visited.at<uchar>(q)=1;
        const cv::Point2f raw(q.x*step,q.y*step);
        if(cv::norm(raw-center)>config_.depth_grow_max_radius||MaskAt(prior,raw)) continue;
        const cv::Rect block(q.x*step,q.y*step,std::min(step,depth.cols-q.x*step),std::min(step,depth.rows-q.y*step));
        if(!prior.empty()&&cv::countNonZero(prior(block))) continue;
        const double d=DepthAt(depth,raw);
        if(!ValidDepth(d)||std::abs(d-seed_depth)>=0.15) continue;
        // Do not paint invalid-depth or prior pixels hidden inside a coarse cell.
        for(int y=q.y*step;y<std::min(depth.rows,(q.y+1)*step);++y)
            for(int x=q.x*step;x<std::min(depth.cols,(q.x+1)*step);++x) {
                const cv::Point2f p(x,y);const double value=DepthAt(depth,p);
                if(ValidDepth(value)&&std::abs(value-seed_depth)<0.15&&!MaskAt(prior,p)&&cv::norm(p-center)<=config_.depth_grow_max_radius)
                    result.at<uchar>(y,x)=255;
            }
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) if(dx||dy) queue.emplace(q.x+dx,q.y+dy);
    }
    return result;
}
DynamicFilter::Result DynamicFilter::FilterDynamicKeyPoints(const cv::Mat& gray,const cv::Mat& depth,
    const std::vector<cv::KeyPoint>& keys,const std::vector<SegObject>& objects,const cv::Mat& camera,
    const cv::Mat& distortion,double timestamp) {
    if(gray.type()!=CV_8UC1||depth.type()!=CV_32FC1||gray.size()!=depth.size())
        throw std::invalid_argument("DynamicFilter requires grayscale and registered metric float depth");
    cv::Mat kd; camera.convertTo(kd,CV_64F); const cv::Matx33d K=kd;
    // Rectify the registered depth for exact pinhole inverse projection. Raw image
    // coordinates remain in use for LK, semantic masks, and feature indices.
    const bool distorted=!distortion.empty()&&cv::norm(distortion)>1e-10;
    cv::Mat pinhole_depth;
    if(distorted) {
        cv::Mat mx,my;
        cv::initUndistortRectifyMap(camera,distortion,cv::Mat(),camera,gray.size(),CV_32FC1,mx,my);
        cv::remap(depth,pinhole_depth,mx,my,cv::INTER_NEAREST,cv::BORDER_CONSTANT,0);
    } else pinhole_depth=depth;
    if(!history_.empty() && (history_.back().gray.size()!=gray.size() || timestamp<=history_.back().timestamp || timestamp-history_.back().timestamp>0.5)) Reset();
    Result result; result.frame_id=next_frame_id_;
    result.reference_frame_id=history_.empty()?next_frame_id_:history_.front().id;
    result.reference_age=int(result.frame_id-result.reference_frame_id);
    result.reference_dt=history_.empty()?0:timestamp-history_.front().timestamp;
    cv::Mat prior=cv::Mat::zeros(gray.size(),CV_8U);
    for(const auto& o:objects) if(o.is_prior_dynamic&&!o.mask.empty()) cv::bitwise_or(prior,o.mask,prior);
    result.final_mask=prior.clone(); result.unknown_mask=cv::Mat::zeros(gray.size(),CV_8U);
    std::vector<cv::Point2f> current;
    for(const auto& k:keys) current.push_back(k.pt);
    // Additional uniform probes give low-texture/unknown objects a fair grid vote;
    // no descriptors or MapPoints are created by these probes (Milestone 4 is separate).
    for(int y=12;y<gray.rows;y+=12) for(int x=12;x<gray.cols;x+=12) current.emplace_back(x,y);
    if(!history_.empty() && !current.empty()) {
        std::vector<cv::Point2f> reference_pixels,back,current_un,reference_un;
        std::vector<uchar> ok,okback; std::vector<float> error,errorback;
        std::vector<bool> matched;
        size_t selected=SelectReference();
        result.pre_reference_age=int(result.frame_id-history_[selected].id);
        if(history_.back().pose_valid&&history_[selected].pose_valid) {
            const auto pre=RelativePose(history_.back().Tcw,history_[selected].Tcw);
            result.pre_reference_rotation_deg=RotationDegrees(pre);
            result.pre_reference_translation_m=cv::norm(cv::Vec3d(pre(0,3),pre(1,3),pre(2,3)));
        }
        for(int attempt=0;attempt<2;++attempt) {
            const auto& reference=history_[selected];
            ++result.reference_trials;
            result.pose_valid=false;result.pose_inliers=0;result.Tcr=cv::Matx44d::eye();
            result.reference_rotation_deg=invalid;result.reference_translation_m=invalid;result.pnp_inlier_ratio=0;
            cv::calcOpticalFlowPyrLK(gray,reference.gray,current,reference_pixels,ok,error,cv::Size(21,21),3);
            cv::calcOpticalFlowPyrLK(reference.gray,gray,reference_pixels,back,okback,errorback,cv::Size(21,21),3);
            current_un=current; reference_un=reference_pixels;
            if(distorted) {
                cv::undistortPoints(current,current_un,camera,distortion,cv::noArray(),camera);
                cv::undistortPoints(reference_pixels,reference_un,camera,distortion,cv::noArray(),camera);
            }
            std::vector<cv::Point3f> object_points; std::vector<cv::Point2f> image_points;
            matched.assign(current.size(),false);
            for(size_t i=0;i<current.size();++i) {
                const double dl=DepthAt(reference.depth,reference_un[i]),dc=DepthAt(pinhole_depth,current_un[i]);
                matched[i]=ok[i]&&okback[i]&&error[i]<30&&cv::norm(back[i]-current[i])<=1.5&&ValidDepth(dl)&&ValidDepth(dc);
                if(!matched[i]||MaskAt(prior,current[i])||MaskAt(reference.prior,reference_pixels[i])) continue;
                const auto Pr=BackProject(reference_un[i],dl,K);
                object_points.emplace_back(Pr[0],Pr[1],Pr[2]); image_points.push_back(current_un[i]);
            }
            result.pnp_candidates=int(object_points.size());
            if(object_points.size()>=8) {
                cv::Mat rvec,tvec,inliers;
                // PnP maps REFERENCE-camera 3D to CURRENT-camera pixels, hence directly Tcr.
                if(cv::solvePnPRansac(object_points,image_points,camera,cv::noArray(),rvec,tvec,false,200,2.0,0.99,inliers,cv::SOLVEPNP_EPNP)&&inliers.rows>=8) {
                    std::vector<cv::Point3f> in3; std::vector<cv::Point2f> in2;
                    for(int j=0;j<inliers.rows;++j) { const int i=inliers.at<int>(j);in3.push_back(object_points[i]);in2.push_back(image_points[i]); }
                    cv::solvePnP(in3,in2,camera,cv::noArray(),rvec,tvec,true,cv::SOLVEPNP_ITERATIVE);
                    cv::Mat R;cv::Rodrigues(rvec,R);
                    for(int r=0;r<3;++r) {for(int c=0;c<3;++c) result.Tcr(r,c)=R.at<double>(r,c);result.Tcr(r,3)=tvec.at<double>(r);}
                    result.pose_valid=true;result.pose_inliers=inliers.rows;
                }
            }
            if(result.pose_valid) {
                result.reference_rotation_deg=RotationDegrees(result.Tcr);
                result.pnp_inlier_ratio=double(result.pose_inliers)/result.pnp_candidates;
                result.reference_translation_m=cv::norm(cv::Vec3d(result.Tcr(0,3),result.Tcr(1,3),result.Tcr(2,3)));
            }
            if(attempt==0) result.initial_pnp_inlier_ratio=result.pnp_inlier_ratio;
            const bool degraded=NeedsFallback(result.pose_valid,result.pose_inliers,result.pnp_inlier_ratio,
                result.reference_rotation_deg,result.reference_translation_m);
            if(!degraded||selected==history_.size()-1) break;
            selected=history_.size()-1;result.reference_fallback=true;
        }
        const auto& reference=history_[selected];
        result.reference_frame_id=reference.id;
        result.reference_age=int(result.frame_id-reference.id);
        result.reference_dt=timestamp-reference.timestamp;
        result.depth_grow_allowed=result.pose_valid&&AllowDepthGrowth(result.reference_rotation_deg,result.pnp_inlier_ratio);
        result.recovery_allowed=result.pose_valid&&AllowRecovery(result.reference_rotation_deg,result.pnp_inlier_ratio,result.reference_age);
        if(result.pose_valid) {
            std::vector<double> e3(current.size(),invalid),ed(current.size(),invalid);
            int valid[192]={},abnormal[192]={};
            std::vector<cv::Point2f> anomaly_points[192];
            for(size_t i=0;i<current.size();++i) {
                const double dc=DepthAt(pinhole_depth,current_un[i]);
                if(!ValidDepth(dc)) continue;
                const auto Pc=BackProject(current_un[i],dc,K);
                if(matched[i]) { e3[i]=SceneFlowResidual(BackProject(reference_un[i],DepthAt(reference.depth,reference_un[i]),K),Pc,result.Tcr);++result.valid_matches; }
                else {
                    if(!DepthResidual(Pc,result.Tcr,K,reference.depth,ed[i],reference.prior,distortion)) continue;
                    if(ed[i]>config_.depth_th) {++result.disocclusion_skipped;continue;}
                }
                if(MaskAt(prior,current[i])||(!std::isfinite(e3[i])&&!std::isfinite(ed[i]))) continue;
                const int cell=std::min(11,int(current[i].y*12/gray.rows))*16+std::min(15,int(current[i].x*16/gray.cols));
                ++valid[cell];if(IsAnomaly(e3[i],ed[i])) {++abnormal[cell];anomaly_points[cell].push_back(current[i]);}
            }
            result.final_mask.setTo(0);
            for(const auto& o:objects) if(o.is_prior_dynamic&&!o.mask.empty()) {
                std::vector<double> residuals;
                for(size_t i=0;i<current.size();++i) if(MaskAt(o.mask,current[i])&&std::isfinite(e3[i])) residuals.push_back(e3[i]);
                Result::InstanceMotion instance;instance.class_id=o.class_id;instance.bbox=o.bbox;
                instance.valid_matches=int(residuals.size());
                if(!residuals.empty()) {
                    std::sort(residuals.begin(),residuals.end());const size_t n=residuals.size();
                    instance.median_e3d=n%2?residuals[n/2]:0.5*(residuals[n/2-1]+residuals[n/2]);
                }
                instance.recovered=config_.enable_recovery&&result.recovery_allowed&&IsStatic(residuals,config_.static_th);
                result.instance_motion.push_back(instance);
                if(instance.recovered) {
                    ++result.recovered_objects;
                    for(const auto& k:keys) if(MaskAt(o.mask,k.pt)) ++result.recovered_features;
                } else cv::bitwise_or(result.final_mask,o.mask,result.final_mask);
            }
            if(config_.enable_cluster) {
                cv::Mat seeds=cv::Mat::zeros(12,16,CV_8U);
                for(int i=0;i<192;++i) if(valid[i]>=3&&abnormal[i]*2>valid[i]) { seeds.at<uchar>(i/16,i%16)=255;++result.seed_cells; }
                cv::Mat grown=cv::Mat::zeros(gray.size(),CV_8U);
                if(config_.enable_depth_grow&&result.depth_grow_allowed) for(int cell=0;cell<192;++cell) if(seeds.at<uchar>(cell/16,cell%16)) {
                    const cv::Mat region=GrowDepthRegion(depth,prior,anomaly_points[cell]);
                    cv::bitwise_or(grown,region,grown);
                }
                cv::Mat labels;result.clusters=cv::connectedComponents(seeds,labels,8,CV_32S)-1;
                // Rasterize each connected component on the original image grid.
                for(int label=1;label<=result.clusters;++label) {
                    cv::Mat component=cv::Mat::zeros(gray.size(),CV_8U);
                    for(int y=0;y<12;++y) for(int x=0;x<16;++x) if(labels.at<int>(y,x)==label)
                        component(cv::Rect(x*gray.cols/16,y*gray.rows/12,(x+1)*gray.cols/16-x*gray.cols/16,(y+1)*gray.rows/12-y*gray.rows/12)).setTo(255);
                    component.setTo(0,prior);
                    cv::bitwise_or(result.unknown_mask,component,result.unknown_mask);
                    for(const auto& o:objects) if(!o.is_prior_dynamic&&!o.mask.empty()) {
                        cv::Mat overlap;cv::bitwise_and(component,o.mask,overlap);
                        if(MergeInstance(cv::countNonZero(overlap),cv::countNonZero(o.mask))) cv::bitwise_or(result.unknown_mask,o.mask,result.unknown_mask);
                    }
                }
                cv::Mat extra;cv::bitwise_not(result.unknown_mask,extra);cv::bitwise_and(extra,grown,extra);
                result.growth_pixels=cv::countNonZero(extra);
                cv::bitwise_or(result.unknown_mask,grown,result.unknown_mask);
                // Completion may bring a semantic instance above the configured instance threshold.
                if(config_.enable_depth_grow) for(const auto& object:objects) if(!object.is_prior_dynamic&&!object.mask.empty()) {
                    cv::Mat overlap;cv::bitwise_and(result.unknown_mask,object.mask,overlap);
                    if(MergeInstance(cv::countNonZero(overlap),cv::countNonZero(object.mask)))
                        cv::bitwise_or(result.unknown_mask,object.mask,result.unknown_mask);
                }
                if(!GuardUnknownMask(result,prior)) cv::bitwise_or(result.final_mask,result.unknown_mask,result.final_mask);
            }
        }
    }
    cv::dilate(result.final_mask,result.final_mask,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(5,5)));
    result.dynamic.resize(keys.size(),false);
    for(size_t i=0;i<keys.size();++i) result.dynamic[i]=MaskAt(result.final_mask,keys[i].pt);
    HistoryFrame frame;frame.gray=gray.clone();frame.depth=pinhole_depth.clone();frame.prior=prior.clone();
    frame.timestamp=timestamp;frame.id=next_frame_id_++;history_.push_back(std::move(frame));
    while(history_.size()>static_cast<size_t>(config_.ref_frame_stride)) history_.pop_front();
    return result;
}
}
