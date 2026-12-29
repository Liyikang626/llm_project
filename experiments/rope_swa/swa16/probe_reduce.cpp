// Exact pair sums in O(T*D) for the causal intervals [left[m],m].
// Q contiguous [T,12,128], K contiguous [T,4,128]. Pairs use physical
// coordinates (i,16+i), even when the local layer only rotates i=0..7.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void reduce_swa16(int T, int F, const float *q, const float *k,
                              const int64_t *left, double *out) {
    constexpr int D=128, M=16, Y=M*3+D*2;
#pragma omp parallel for schedule(static)
    for (int h=0;h<12;h++) {
        double s[D]={}, abs_s[D]={}, r[M]={};
        double *A=out+h*Y, *B=A+M, *C=B+M, *dot=C+M, *abs_dot=dot+D;
        std::fill_n(A,Y,0.);
        int lo=0;
        for (int m=0;m<T;m++) {
            auto update=[&](int t, double sign) {
                const float *v=k+(t*4+h/3)*D;
                for (int j=0;j<D;j++) {
                    s[j]+=sign*v[j];
                    abs_s[j]+=sign*std::abs(v[j]);
                }
                for (int i=0;i<F;i++) {
                    const double u=v[i], w=v[i+M];
                    r[i]+=sign*std::sqrt(u*u+w*w);
                }
            };
            if (left[m]==m) {
                std::fill_n(s,D,0.);
                std::fill_n(abs_s,D,0.);
                std::fill_n(r,M,0.);
                lo=m;
            }
            for (;lo<left[m];lo++) update(lo,-1.);
            update(m,1.);
            const float *p=q+(m*12+h)*D;
            for (int i=0;i<F;i++) {
                const double u=p[i],v=p[M+i];
                A[i]+=u*s[i]+v*s[M+i];
                B[i]+=u*s[M+i]-v*s[i];
                C[i]+=std::sqrt(u*u+v*v)*r[i];
            }
            // Exporter selects only nonrotating coordinates. Retain all raw
            // pre-rotation products here for an independent consistency check.
            for (int j=0;j<D;j++) {
                dot[j]+=p[j]*s[j];
                abs_dot[j]+=std::abs(p[j])*abs_s[j];
            }
        }
    }
}
