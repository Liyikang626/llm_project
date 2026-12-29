// Double-precision decomposition of each legal pair. Query-major order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void partition(int T,const float* q,const float* k,const int64_t* low,
                          const double* trig,double* output){
    constexpr int H=12, D=128, F=18;
    auto rotate=[&](const float* src,int t,double* dst){
        const double* a=trig+32*t;
        for(int i=0;i<16;i++){
            dst[i]=src[i]*a[i]-src[i+16]*a[i+16];
            dst[i+16]=src[i]*a[i+16]+src[i+16]*a[i];
        }
        for(int i=32;i<D;i++) dst[i]=src[i];
    };
#pragma omp parallel for schedule(static)
    for(int h=0;h<H;h++){
        auto* out=output+h*F;
        std::vector<double> keys(T*D);
        for(int n=0;n<T;n++) rotate(k+(4*n+h/3)*D,n,&keys[n*D]);
        for(int m=0;m<T;m++){
            alignas(64) double u[D];
            rotate(q+(m*H+h)*D,m,u);
            const int width=m-low[m]+1;
            double r=0,nop=0,s=0,ar=0,an=0,as=0,rr=0,nn=0,ss=0,abs7=0;
            double pre=0,apre=0,pp=0;
            for(int n=low[m];n<=m;n++){
                const double* v=&keys[n*D];
                double R=0,N=0;
#pragma omp simd reduction(+:R)
                for(int j=0;j<32;j++) R+=u[j]*v[j];
#pragma omp simd reduction(+:N)
                for(int j=32;j<128;j++) N+=u[j]*v[j];
                double S=R+N;
                r+=R;nop+=N;s+=S;ar+=std::abs(R);an+=std::abs(N);as+=std::abs(S);
                rr+=R*R;nn+=N*N;ss+=S*S;
                abs7+=std::abs(u[7]*v[7]+u[23]*v[23]);
                const float* q0=q+(m*H+h)*D;
                const float* k0=k+(4*n+h/3)*D;
                double before=0;
#pragma omp simd reduction(+:before)
                for(int j=0;j<32;j++) before+=double(q0[j])*k0[j];
                double P=N+before;
                pre+=P;apre+=std::abs(P);pp+=P*P;
            }
            out[0]+=width;out[1]+=r;out[2]+=nop;out[3]+=s;
            out[4]+=ar;out[5]+=an;out[6]+=as;
            out[7]+=rr;out[8]+=nn;out[9]+=ss;
            out[10]+=r*r/width;out[11]+=nop*nop/width;out[12]+=s*s/width;
            out[13]+=pre;out[14]+=apre;out[15]+=pp;
            out[16]+=abs7;out[17]+=width*(width-1.)/2;
        }
    }
}
