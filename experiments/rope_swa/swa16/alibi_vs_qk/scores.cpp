#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// All coordinates contribute to the scaled content score x. The bias is added
// once per head. Rotation in double precision is equivalent to R_(n-m).
extern "C" void compare_scores(int T,const float* q,const float* k,const int64_t* lo,
                               const double* trig,const double* slopes,double* accum,double* rows){
    constexpr int H=12, D=128, B=514, F=12, G=7;
    const double scale=1/std::sqrt(128.);
    auto rotate=[&](const float* src,int t,double* dst){
        const double* a=trig+t*32;
        for(int i=0;i<16;i++){
            dst[i]=src[i]*a[i]-src[i+16]*a[i+16];
            dst[i+16]=src[i]*a[i+16]+src[i+16]*a[i];
        }
        for(int i=32;i<D;i++) dst[i]=src[i];
    };
#pragma omp parallel for schedule(static)
    for(int h=0;h<H;h++){
        std::vector<double> keys(T*D),score(T);
        for(int n=0;n<T;n++) rotate(k+(4*n+h/3)*D,n,&keys[n*D]);
        double* aq=rows+h*G;
        const double slope=slopes[h];
        for(int m=0;m<T;m++){
            alignas(64) double u[D];
            rotate(q+(m*H+h)*D,m,u);
            double max_x=-INFINITY,max_logit=-INFINITY,sum_x=0,sum_b=0;
            int best_x=-1,best_logit=-1;
            const int width=m-lo[m]+1;
            // Combine long-range keys within this query before accumulating the
            // global overflow bin. This keeps tiny weights at long distances.
            double far[F]={};
            for(int n=lo[m];n<=m;n++){
                const double* v=&keys[n*D];
                double dot=0;
#pragma omp simd reduction(+:dot)
                for(int i=0;i<D;i++) dot+=u[i]*v[i];
                int d=m-n;
                double x=dot*scale,b=slope*d;
                score[d]=x;
                double* z=d>=B-1?far:accum+(h*B+d)*F;
                z[0]++;z[1]+=x;z[2]+=std::abs(x);z[3]+=b;z[4]+=b>std::abs(x);
                z[5]+=x*x;z[6]+=b*b;z[7]+=d;
                sum_x+=x;sum_b+=b;
                if(x>max_x){max_x=x;best_x=n;}
                if(x-b>max_logit){max_logit=x-b;best_logit=n;}
            }
            if(width>1){
                aq[0]++;aq[1]+=best_x!=best_logit;aq[2]+=m-best_x;aq[3]+=m-best_logit;
            }
            aq[4]+=sum_x*sum_x/width;
            aq[5]+=sum_b*sum_b/width;
            aq[6]++;
            double denom=0;
            for(int d=0;d<width;d++) denom+=std::exp(score[d]-slope*d-max_logit);
            for(int d=0;d<width;d++){
                double x=score[d],b=slope*d;
                double w=std::exp(x-b-max_logit)/denom;
                double* z=d>=B-1?far:accum+(h*B+d)*F;
                z[8]+=w;z[9]+=w*std::abs(x);z[10]+=w*b;z[11]+=w*(b>std::abs(x));
            }
            if(width>=B) for(int j=0;j<F;j++) accum[(h*B+B-1)*F+j]+=far[j];
        }
    }
}
