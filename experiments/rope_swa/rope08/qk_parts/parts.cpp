// Each output row contains sums over REAL causal pairs, never averages of
// coordinates. P: plane 7, X: remaining planes, R=P+X, N: nonrotating, S=R+N.
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

extern "C" void parts(int T, const float* q, const float* k, const int64_t* lo,
                      const double* trig, double* dist, double* query) {
    constexpr int D=128, H=24, W=513, F=17, G=11;
    // Rotate in double precision. Using the same position origin within each
    // row is valid because only the relative rotation matters. lo resets at EOD.
    auto rotate=[&](const float* src,int pos,double* dst){
        const double* t=trig+32*pos;
        for(int j=0;j<16;j++){
            dst[j]=src[j]*t[j]-src[j+16]*t[j+16];
            dst[j+16]=src[j]*t[j+16]+src[j+16]*t[j];
        }
        for(int j=32;j<D;j++) dst[j]=src[j];
    };
#pragma omp parallel for schedule(static)
    for(int h=0;h<H;h++){
        std::vector<double> keys(T*D);
        for(int n=0;n<T;n++) rotate(k+(n*4+h/6)*D,n,&keys[n*D]);
        double* rowstat=query+h*G;
        for(int m=0;m<T;m++){
            alignas(64) double u[D];
            rotate(q+(m*H+h)*D,m,u);
            int count=m-lo[m]+1;
            double best[5]={-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
            int pick[5]={};
            double sums[6]={};
            for(int n=lo[m];n<=m;n++){
                const double* v=&keys[n*D];
                double R=0,N=0;
#pragma omp simd reduction(+:R)
                for(int j=0;j<32;j++) R+=u[j]*v[j];
#pragma omp simd reduction(+:N)
                for(int j=32;j<128;j++) N+=u[j]*v[j];
                double P=u[7]*v[7]+u[23]*v[23], X=R-P, S=N+R;
                double* a=dist+(h*W+(m-n))*F;
                a[0]+=1; a[1]+=N; a[2]+=R; a[3]+=P; a[4]+=X; a[5]+=S;
                a[6]+=std::abs(N); a[7]+=std::abs(R); a[8]+=std::abs(P);
                a[9]+=std::abs(X); a[10]+=std::abs(S);
                a[11]+=N*N; a[12]+=R*R; a[13]+=P*P; a[14]+=X*X;
                a[15]+=S*S; a[16]+=(S-P)*(S-P);
                const double val[5]={S,R,N+P,N,N+X};
                for(int j=0;j<5;j++) if(val[j]>best[j]){best[j]=val[j]; pick[j]=n;}
                sums[0]+=N; sums[1]+=R; sums[2]+=P; sums[3]+=X; sums[4]+=S; sums[5]+=S-P;
            }
            if(count>1){
                rowstat[0]++;
                for(int j=1;j<5;j++) rowstat[j]+=(pick[j]!=pick[0]);
            }
            for(int j=0;j<6;j++) rowstat[5+j]+=sums[j]*sums[j]/count;
        }
    }
}
