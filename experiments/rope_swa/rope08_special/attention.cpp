// Input Q,K after QK-Norm, before rotary embedding. Use real token IDs, no text export.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
constexpr int H=24,K=4,D=128,M=5,R=9,B=514,F=4;
extern "C" void measure(int len,int n,int wide,const int *qs,const int *toks,const int *start,
    const float *Q,const float *keys,const int *pk,const double *trig,double *dist,double *aux,double *content){
  // One loop per head. All queries have at least one earlier token.
  #pragma omp parallel for schedule(static)
  for(int h=0;h<H;h++){
    const int z=pk[h];
    std::vector<double> a(M*len);
    for (int j=0;j<n;j++){
      int t=qs[j],last=wide?t-start[t]:std::min(512,t-start[t]),his=last+1;
      bool ok=t-start[t]>=512;
      const float *q=Q+(H*t+h)*D;
      double best[M]; int which[M]={};
      std::fill(best,best+M,-1e100);
      for(int d=0;d<his;d++){
        const float *k=keys+((t-d)*K+h/6)*D;
        const double *cosine=trig+d*32,*sine=cosine+16;
        double N=0,P=0;
        #pragma omp simd reduction(+:N)
        for(int i=32;i<D;i++)N+=double(q[i])*k[i];
        #pragma omp simd reduction(+:P)
        for(int i=0;i<16;i++){
          double u=q[i],v=q[i+16],b=k[i],c=k[i+16];
          P+=(u*b+v*c)*cosine[i]+(u*c-v*b)*sine[i];
        }
        auto dot=[&](int i){return double(q[i])*k[i]+double(q[i+16])*k[i+16];};
        auto wave=[&](int i){return dot(i)*cosine[i]+(double(q[i])*k[i+16]-double(q[i+16])*k[i])*sine[i];};
        double s=N+P,p=wave(z),vals[M]={s,s-p,s-p+dot(z),s-wave(7),P};
        for(int m=0;m<M;m++){
          double v=vals[m]/std::sqrt(128.);
          a[m*len+d]=v;
          if (v>best[m]){best[m]=v;which[m]=d;}
        }
      }
      double norm[M]={};
      for(int m=0;m<M;m++){
        for(int d=0;d<his;d++){
          double e=std::exp(a[m*len+d]-best[m]);
          a[m*len+d]=e;norm[m]+=e;
        }
      }
      double entropy[M]={},avg[M]={},tv[M]={},hits[F]={};
      for(int d=0;d<his;d++){
        double p=a[d]/norm[0];
        int bin=std::min(d,513),s=t-d;
        bool event[F]={d>0&&toks[s]==toks[t],d>0&&s>start[t]&&toks[s-1]==toks[t],
            d>0&&t+1<len&&start[t+1]==start[t]&&toks[s]==toks[t+1],s==start[t]};
        for(int f=0;f<F;f++)if(event[f]){
          hits[f]+=p;
          if(ok)content[(h*F+f)*B+bin]+=1.;
        }
        for(int m=0;m<M;m++){
          double v=a[m*len+d]/norm[m];
          if(v>0)entropy[m]-=v*std::log(v);
          avg[m]+=v*d;
          tv[m]+=0.5*std::abs(v-p);
          if(ok)dist[(h*(M+1)+m)*B+bin]+=v;
        }
      }
      if(ok)dist[(h*(M+1)+M)*B+std::min(513,which[0])]+=1.;
      for(int subset=0;subset<=(int)ok;subset++){
        for(int m=0;m<M;m++){
          double *out=aux+((h*2+subset)*M+m)*(R+F);
          out[0]++;out[1]+=avg[m];out[2]+=entropy[m];out[3]+=tv[m];out[4]+=(which[m]!=which[0]);
          out[5]+=1./norm[m];out[6]+=a[m*len]/norm[m];out[7]+=a[m*len+1]/norm[m];out[8]+=(which[m]==1);
          if(!m)for(int f=0;f<F;f++)out[R+f]+=hits[f];
        }
      }
    }
  }
}
