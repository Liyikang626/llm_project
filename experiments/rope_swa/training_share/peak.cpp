// Extremes of scaled QK over all visible pairs. No attention bias is added.
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
extern "C" void peaks(int T,const float* q,const float* k,const int64_t* lo,
                      const double* trig,double* out){
    auto rotate=[&](const float* src,int t,double* dst){
        auto* w=trig+32*t;
        for(int i=0;i<16;i++){
            dst[i]=src[i]*w[i]-src[i+16]*w[i+16];
            dst[i+16]=src[i]*w[i+16]+src[i+16]*w[i];
        }
        for(int i=32;i<128;i++)dst[i]=src[i];
    };
#pragma omp parallel for schedule(static)
    for(int h=0;h<12;h++){
        std::vector<double> keys(T*128);
        for(int n=0;n<T;n++)rotate(k+(4*n+h/3)*128,n,&keys[n*128]);
        double largest=-INFINITY,smallest=INFINITY,tot=0,abs_tot=0,count=0;
        int maxd=-1,mind=-1;
        for(int m=0;m<T;m++){
            alignas(64) double u[128];rotate(q+(12*m+h)*128,m,u);
            double s=0,a=0;
            for(int n=lo[m];n<=m;n++){
                const double* v=&keys[128*n];double dot=0;
#pragma omp simd reduction(+:dot)
                for(int i=0;i<128;i++)dot+=u[i]*v[i];
                if(dot>largest){largest=dot;maxd=m-n;}
                if(dot<smallest){smallest=dot;mind=m-n;}
                s+=dot;a+=std::abs(dot);
            }
            count+=m-lo[m]+1;tot+=s;abs_tot+=a;
        }
        double* p=out+7*h;
        p[0]=largest/std::sqrt(128.);p[1]=smallest/std::sqrt(128.);
        p[2]=maxd;p[3]=mind;p[4]=count;p[5]=tot;p[6]=abs_tot;
    }
}
