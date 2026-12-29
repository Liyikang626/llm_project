// Direct inner products on the same complete windows. No scaling or softmax.
#include <algorithm>
#include <cmath>
#include <vector>
constexpr int W=513,H=6,D=128;
extern "C" void raw(int n,int jobs,const int* ids,const float* q,const float* k,const float* qr,const float* kr,double* out){
    #pragma omp parallel for schedule(dynamic,1)
    for(int u=0;u<H*jobs;++u){
        int lo=(u%jobs)*n/jobs,hi=(u%jobs+1)*n/jobs,h=u/jobs;
        double *s=out+u*W*6;
        for(int j=lo;j<hi;++j){
            int m=ids[j];
            auto a=q+(m*H+h)*D,b=qr+(m*H+h)*D;
            double gap=0;
            for(int d=0;d<W;++d){
                auto c=k+(m-d)*D,e=kr+(m-d)*D;
                double x=0,y=0;
                #pragma omp simd reduction(+:x,y)
                for(int f=0;f<D;++f){
                    x+=double(a[f])*c[f]; y+=double(b[f])*e[f];
                }
                s[d]+=x;s[d+W]+=y;s[d+2*W]+=x*x;s[d+3*W]+=y*y;
                if(d==0)gap=y;
                if(d==1){s[d+4*W]+=y-gap;s[d+5*W]+=(y>gap);}
            }
        }
    }
}
