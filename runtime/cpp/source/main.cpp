#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <time.h>

namespace {
constexpr int kSize = 256, kChannels = 3, kDim = 384;
constexpr int kGrid = 16, kPatchCount = kGrid * kGrid;
constexpr float kMean[kChannels] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[kChannels] = {0.229f, 0.224f, 0.225f};
double now_ms() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1000.0+t.tv_nsec/1e6; }
uint16_t f2h(float v) { _Float16 h = static_cast<_Float16>(v); uint16_t b; std::memcpy(&b,&h,2); return b; }
float h2f(uint16_t b) { _Float16 h; std::memcpy(&h,&b,2); return static_cast<float>(h); }
bool write_bin(const char *path, const void *data, size_t n) { FILE *f=std::fopen(path,"wb"); if(!f)return false; bool ok=std::fwrite(data,1,n,f)==n; return std::fclose(f)==0&&ok; }
bool feature_images(const uint16_t *cls, const uint16_t *patch, cv::Mat &patch_img, cv::Mat &cls_img) {
    const int ref=(kGrid/2)*kGrid+kGrid/2; double ref_norm=0;
    for(int d=0;d<kDim;++d){double v=h2f(patch[ref*kDim+d]);if(!std::isfinite(v))return false;ref_norm+=v*v;}
    if(ref_norm<=1e-24)return false;
    cv::Mat small(kGrid,kGrid,CV_8UC1), csmall(16,24,CV_8UC1);
    for(int i=0;i<kPatchCount;++i){double dot=0,norm=0;for(int d=0;d<kDim;++d){double a=h2f(patch[i*kDim+d]),b=h2f(patch[ref*kDim+d]);if(!std::isfinite(a)||!std::isfinite(b))return false;dot+=a*b;norm+=a*a;}if(norm<=1e-24)return false;double c=std::max(-1.0,std::min(1.0,dot/std::sqrt(norm*ref_norm)));small.at<uint8_t>(i/kGrid,i%kGrid)=static_cast<uint8_t>(std::nearbyint((c+1)*127.5));}
    for(int i=0;i<kDim;++i){float v=h2f(cls[i]);if(!std::isfinite(v))return false;v=std::max(-2.0f,std::min(2.0f,v));csmall.at<uint8_t>(i/24,i%24)=static_cast<uint8_t>(std::nearbyint((v+2)*63.75f));}
    cv::resize(small,patch_img,cv::Size(kSize,kSize),0,0,cv::INTER_NEAREST); cv::resize(csmall,cls_img,cv::Size(384,256),0,0,cv::INTER_NEAREST); return true;
}
void fit(const cv::Mat &src, cv::Mat &dst, int w, int h) { double r=std::min((double)w/src.cols,(double)h/src.rows); cv::resize(src,dst,cv::Size(std::max(1,(int)(src.cols*r)),std::max(1,(int)(src.rows*r))),0,0,cv::INTER_AREA); }
void place(cv::Mat &canvas,const cv::Mat &img,int x,int y,int w,int h){cv::Mat r;fit(img,r,w,h);cv::Mat roi=canvas(cv::Rect(x,y,r.cols,r.rows));if(r.channels()==1)cv::cvtColor(r,r,cv::COLOR_GRAY2BGR);r.copyTo(roi);}
void text(cv::Mat &c,const char *s,int x,int y){cv::putText(c,s,cv::Point(x,y),cv::FONT_HERSHEY_SIMPLEX,.72,cv::Scalar(230,230,230),2,cv::LINE_AA);}
}
int main(int argc,char **argv){
    if(argc!=4){std::fprintf(stderr,"usage: %s <metadata.bin> <image.jpg> <new_output_dir>\n",argv[0]);return 2;}
    const char *meta=argv[1],*image_path=argv[2],*out=argv[3]; if(::mkdir(out,0755)!=0){std::perror("output directory (must be new)");return 2;}
    double total=now_ms(),st=now_ms(); dinov3_engine *eng=dinov3_open(meta); double init=now_ms()-st; if(!eng){std::fprintf(stderr,"model: %s\n",dinov3_error());return 1;}
    st=now_ms(); cv::Mat source=cv::imread(image_path,cv::IMREAD_COLOR); double read=now_ms()-st; if(source.empty()){std::fprintf(stderr,"cannot read JPG: %s\n",image_path);dinov3_close(eng);return 1;}
    st=now_ms(); int side=std::min(source.cols,source.rows),cx=(source.cols-side)/2,cy=(source.rows-side)/2; cv::Mat crop=source(cv::Rect(cx,cy,side,side)).clone(),resized; cv::resize(crop,resized,cv::Size(kSize,kSize),0,0,cv::INTER_LINEAR);cv::cvtColor(resized,resized,cv::COLOR_BGR2RGB); static uint16_t input[kChannels*kSize*kSize]; for(int c=0;c<kChannels;++c)for(int y=0;y<kSize;++y)for(int x=0;x<kSize;++x){float p=resized.at<cv::Vec3b>(y,x)[c]/255.0f;input[c*kSize*kSize+y*kSize+x]=f2h((p-kMean[c])/kStd[c]);} double prep=now_ms()-st;
    static uint16_t cls[kDim],patch[kPatchCount*kDim];double run=0;st=now_ms();int rc=dinov3_infer(eng,input,cls,patch,&run);double infer=now_ms()-st;dinov3_close(eng);if(rc){std::fprintf(stderr,"inference: %s\n",dinov3_error());return 1;}
    st=now_ms();cv::Mat patch_img,cls_img;if(!feature_images(cls,patch,patch_img,cls_img)){std::fprintf(stderr,"invalid feature output\n");return 1;}double vis=now_ms()-st;
    st=now_ms(); char p[1024];std::snprintf(p,sizeof(p),"%s/input_original.jpg",out);if(!cv::imwrite(p,source))return 1;std::snprintf(p,sizeof(p),"%s/input_crop.jpg",out);if(!cv::imwrite(p,crop))return 1;std::snprintf(p,sizeof(p),"%s/patch_feature.jpg",out);if(!cv::imwrite(p,patch_img))return 1;std::snprintf(p,sizeof(p),"%s/cls_feature.jpg",out);if(!cv::imwrite(p,cls_img))return 1;std::snprintf(p,sizeof(p),"%s/input_fp16.bin",out);if(!write_bin(p,input,sizeof(input)))return 1;std::snprintf(p,sizeof(p),"%s/cls_fp16.bin",out);if(!write_bin(p,cls,sizeof(cls)))return 1;std::snprintf(p,sizeof(p),"%s/patch_fp16.bin",out);if(!write_bin(p,patch,sizeof(patch)))return 1;double save=now_ms()-st;
    double frame=now_ms()-total; cv::Mat panel(720,1600,CV_8UC3,cv::Scalar(24,24,24));place(panel,source,20,50,500,500);place(panel,patch_img,550,50,500,500);place(panel,cls_img,1080,50,480,320);text(panel,"original JPG",20,35);text(panel,"patch cosine map",550,35);text(panel,"CLS channel map",1080,35);char line[160];const char *names[]={"read_ms","preprocess_ms","inference_ms","visualization_ms","save_ms","frame_total_ms"};double vals[]={read,prep,infer,vis,save,frame};for(int i=0;i<6;++i){std::snprintf(line,sizeof(line),"%s: %.3f ms",names[i],vals[i]);text(panel,line,1080,440+i*38);}std::snprintf(p,sizeof(p),"%s/result_panel.jpg",out);if(!cv::imwrite(p,panel))return 1;
    std::snprintf(p,sizeof(p),"%s/timing.json",out);FILE *f=std::fopen(p,"w");if(!f)return 1;std::fprintf(f,"{\"read_ms\":%.6f,\"preprocess_ms\":%.6f,\"inference_ms\":%.6f,\"bsnn_run_wait_ms\":%.6f,\"visualization_ms\":%.6f,\"save_ms\":%.6f,\"model_init_ms\":%.6f,\"frame_total_ms\":%.6f,\"source_width\":%d,\"source_height\":%d,\"crop_x\":%d,\"crop_y\":%d,\"crop_size\":%d,\"input_shape\":[1,3,256,256],\"input_dtype\":\"float16\",\"output_shapes\":{\"cls_token\":[1,384],\"patch_tokens\":[1,256,384]}}\n",read,prep,infer,run,vis,save,init,frame,source.cols,source.rows,cx,cy,side);std::fclose(f);
    std::printf("read=%.3f ms preprocess=%.3f ms inference=%.3f ms visualization=%.3f ms save=%.3f ms frame_total=%.3f ms model_init=%.3f ms\n",read,prep,infer,vis,save,frame,init);std::printf("-> bsnn model inference time : %.3f ms\n",run);std::printf("saved: %s/{input_original.jpg,input_crop.jpg,patch_feature.jpg,cls_feature.jpg,result_panel.jpg,input_fp16.bin,cls_fp16.bin,patch_fp16.bin,timing.json}\n",out);return 0;
}
