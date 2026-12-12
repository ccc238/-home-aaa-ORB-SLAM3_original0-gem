#include "DynamicFilter.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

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
bool DynamicFilter::ValidDepth(double d) { return std::isfinite(d)&&d>=0.2&&d<=6.0; }
cv::Vec3d DynamicFilter::BackProject(const cv::Point2f& p,double d,const cv::Matx33d& K) {
    return cv::Vec3d((p.x-K(0,2))*d/K(0,0),(p.y-K(1,2))*d/K(1,1),d);
}
cv::Matx44d DynamicFilter::RelativePose(const cv::Matx44d& Tcw,const cv::Matx44d& Tlw) {
    return Tcw*Tlw.inv();
}
double DynamicFilter::SceneFlowResidual(const cv::Vec3d& Pl,const cv::Vec3d& Pc,const cv::Matx44d& Tcl) {
    return cv::norm(Pc-Transform(Tcl,Pl));
}
bool DynamicFilter::DepthResidual(const cv::Vec3d& Pc,const cv::Matx44d& Tcl,
    const cv::Matx33d& K,const cv::Mat& last_depth,double& residual) {
    residual=invalid;
    // Exact inverse SE(3): Pl = Rcl^T (Pc - tcl), NOT Tcl * Pc.
    cv::Matx33d R(Tcl(0,0),Tcl(0,1),Tcl(0,2),Tcl(1,0),Tcl(1,1),Tcl(1,2),Tcl(2,0),Tcl(2,1),Tcl(2,2));
    const cv::Vec3d Pl=R.t()*(Pc-cv::Vec3d(Tcl(0,3),Tcl(1,3),Tcl(2,3)));
    if(!std::isfinite(Pl[2])||Pl[2]<=0) return false;
    const cv::Point2f p(K(0,0)*Pl[0]/Pl[2]+K(0,2),K(1,1)*Pl[1]/Pl[2]+K(1,2));
    const double d=DepthAt(last_depth,p);
    if(!ValidDepth(d)) return false;
    residual=std::abs(Pl[2]-d); return true;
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
    return (std::isfinite(a)&&a>config_.scene_flow_th)||(std::isfinite(b)&&b>config_.depth_th);
}
void DynamicFilter::Reset() { last_gray_.release();last_depth_.release();last_prior_.release();last_time_=0; }
DynamicFilter::Result DynamicFilter::FilterDynamicKeyPoints(const cv::Mat& gray,const cv::Mat& depth,
    const std::vector<cv::KeyPoint>& keys,const std::vector<SegObject>& objects,const cv::Mat& camera,
    const cv::Mat& distortion,double timestamp,const cv::Matx44d& initial_Tcl) {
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
    Result result; result.Tcl=initial_Tcl;
    cv::Mat prior=cv::Mat::zeros(gray.size(),CV_8U);
    for(const auto& o:objects) if(o.is_prior_dynamic&&!o.mask.empty()) cv::bitwise_or(prior,o.mask,prior);
    result.final_mask=prior.clone(); result.unknown_mask=cv::Mat::zeros(gray.size(),CV_8U);
    std::vector<cv::Point2f> current;
    for(const auto& k:keys) current.push_back(k.pt);
    // Additional uniform probes give low-texture/unknown objects a fair grid vote;
    // no descriptors or MapPoints are created by these probes (Milestone 4 is separate).
    for(int y=12;y<gray.rows;y+=12) for(int x=12;x<gray.cols;x+=12) current.emplace_back(x,y);
    if(!last_gray_.empty() && last_gray_.size()==gray.size() && timestamp>last_time_ && timestamp-last_time_<=0.5 && !current.empty()) {
        std::vector<cv::Point2f> previous,back,current_un,previous_un;
        std::vector<uchar> ok,okback; std::vector<float> error,errorback;
        cv::calcOpticalFlowPyrLK(gray,last_gray_,current,previous,ok,error,cv::Size(21,21),3);
        cv::calcOpticalFlowPyrLK(last_gray_,gray,previous,back,okback,errorback,cv::Size(21,21),3);
        current_un=current; previous_un=previous;
        if(distorted) {
            cv::undistortPoints(current,current_un,camera,distortion,cv::noArray(),camera);
            cv::undistortPoints(previous,previous_un,camera,distortion,cv::noArray(),camera);
        }
        std::vector<cv::Point3f> object_points; std::vector<cv::Point2f> image_points;
        std::vector<bool> matched(current.size(),false);
        for(size_t i=0;i<current.size();++i) {
            const double dl=DepthAt(last_depth_,previous_un[i]),dc=DepthAt(pinhole_depth,current_un[i]);
            matched[i]=ok[i]&&okback[i]&&error[i]<30&&cv::norm(back[i]-current[i])<=1.5&&ValidDepth(dl)&&ValidDepth(dc);
            if(!matched[i]||MaskAt(prior,current[i])||MaskAt(last_prior_,previous[i])) continue;
            const auto Pl=BackProject(previous_un[i],dl,K);
            object_points.emplace_back(Pl[0],Pl[1],Pl[2]); image_points.push_back(current_un[i]);
        }
        if(object_points.size()>=8) {
            cv::Mat rvec,tvec,inliers;
            // PnP maps LAST-camera 3D to CURRENT-camera pixels, hence directly Tcl.
            if(cv::solvePnPRansac(object_points,image_points,camera,cv::noArray(),rvec,tvec,false,200,2.0,0.99,inliers,cv::SOLVEPNP_EPNP)&&inliers.rows>=8) {
                std::vector<cv::Point3f> in3; std::vector<cv::Point2f> in2;
                for(int j=0;j<inliers.rows;++j) { const int i=inliers.at<int>(j);in3.push_back(object_points[i]);in2.push_back(image_points[i]); }
                cv::solvePnP(in3,in2,camera,cv::noArray(),rvec,tvec,true,cv::SOLVEPNP_ITERATIVE);
                cv::Mat R;cv::Rodrigues(rvec,R);
                for(int r=0;r<3;++r) {for(int c=0;c<3;++c) result.Tcl(r,c)=R.at<double>(r,c);result.Tcl(r,3)=tvec.at<double>(r);}
                result.pose_valid=true;result.pose_inliers=inliers.rows;
            }
        }
        if(result.pose_valid) {
            std::vector<double> e3(current.size(),invalid),ed(current.size(),invalid);
            int valid[192]={},abnormal[192]={};
            for(size_t i=0;i<current.size();++i) {
                const double dc=DepthAt(pinhole_depth,current_un[i]);
                if(!ValidDepth(dc)) continue;
                const auto Pc=BackProject(current_un[i],dc,K);
                if(matched[i]) { e3[i]=SceneFlowResidual(BackProject(previous_un[i],DepthAt(last_depth_,previous_un[i]),K),Pc,result.Tcl);++result.valid_matches; }
                else DepthResidual(Pc,result.Tcl,K,last_depth_,ed[i]);
                if(MaskAt(prior,current[i])||(!std::isfinite(e3[i])&&!std::isfinite(ed[i]))) continue;
                const int cell=std::min(11,int(current[i].y*12/gray.rows))*16+std::min(15,int(current[i].x*16/gray.cols));
                ++valid[cell];if(IsAnomaly(e3[i],ed[i])) ++abnormal[cell];
            }
            if(config_.enable_recovery) {
                result.final_mask.setTo(0);
                for(const auto& o:objects) if(o.is_prior_dynamic&&!o.mask.empty()) {
                    std::vector<double> residuals;
                    for(size_t i=0;i<current.size();++i) if(MaskAt(o.mask,current[i])&&std::isfinite(e3[i])) residuals.push_back(e3[i]);
                    if(IsStatic(residuals,config_.static_th)) {
                        ++result.recovered_objects;
                        for(const auto& k:keys) if(MaskAt(o.mask,k.pt)) ++result.recovered_features;
                    } else cv::bitwise_or(result.final_mask,o.mask,result.final_mask);
                }
            }
            if(config_.enable_cluster) {
                cv::Mat seeds=cv::Mat::zeros(12,16,CV_8U);
                for(int i=0;i<192;++i) if(valid[i]>=3&&abnormal[i]*2>valid[i]) { seeds.at<uchar>(i/16,i%16)=255;++result.seed_cells; }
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
                        if(cv::countNonZero(overlap)>0.30*cv::countNonZero(o.mask)) cv::bitwise_or(result.unknown_mask,o.mask,result.unknown_mask);
                    }
                }
                cv::bitwise_or(result.final_mask,result.unknown_mask,result.final_mask);
            }
        }
    }
    cv::dilate(result.final_mask,result.final_mask,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(5,5)));
    result.dynamic.resize(keys.size(),false);
    for(size_t i=0;i<keys.size();++i) result.dynamic[i]=MaskAt(result.final_mask,keys[i].pt);
    last_gray_=gray.clone();last_depth_=pinhole_depth.clone();last_prior_=prior.clone();last_time_=timestamp;
    return result;
}
}
