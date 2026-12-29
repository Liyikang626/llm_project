// Equal weight per visible pair. Use rolling FP64 sums, separately for each head.
#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void reduce_pairs(int T,int F,const float *q,const float *k,
                              const int64_t *left,double *out) {
#pragma omp parallel for schedule(static)
    for(int h=0;h<12;h++) {
        double s[128]={}, r[64]={}, a[64]={}, b[64]={}, c[64]={}, extra=0;
        int lo=0;
        for(int m=0;m<T;m++) {
            auto update=[&](int t, double sign) {
                const float *v=k+((t*4+h/3)*128);
                for(int i=0;i<128;i++) s[i]+=sign*v[i];
                for(int i=0;i<F;i++) {
                    const double u=v[i], w=v[i+F];
                    r[i]+=sign*std::sqrt(u*u+w*w);
                }
            };
            if(left[m]==m) {
                std::fill_n(s,128,0.);
                std::fill_n(r,64,0.);
                lo=m;
            }
            for(;lo<left[m];lo++) update(lo,-1.);
            update(m,1.);
            const float *p=q+((m*12+h)*128);
            for(int i=0;i<F;i++) {
                const double u=p[i],v=p[F+i];
                a[i]+=u*s[i]+v*s[F+i];
                b[i]+=u*s[F+i]-v*s[i];
                c[i]+=std::sqrt(u*u+v*v)*r[i];
            }
            double z=0;
            for(int i=2*F;i<128;i++) z+=p[i]*s[i];
            extra+=z;
        }
        double *y=out+h*(3*F+1);
        for(int i=0;i<F;i++) {y[i]=a[i]; y[i+F]=b[i]; y[i+2*F]=c[i];}
        y[3*F]=extra;
    }
}
