// Per-query logit and attention decomposition on same-document windows of 513.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
constexpr int D=128,W=513,F=16,H=6,M=40,S=18;
extern "C" void evaluate(int n,int jobs,const int32_t* ids,const float* q,const float* k,const float* qr,const float* kr,
                         double* scores,double* prob,double* rank,double* other){
  const double scale=1./std::sqrt(128.);
  #pragma omp parallel for schedule(dynamic,1)
  for(int b=0;b<H*jobs;++b){
    int h=b/jobs,lo=(b%jobs)*n/jobs,hi=(b%jobs+1)*n/jobs;
    double *V=scores+b*S*W,*P=prob+b*M*W,*R=rank+b*M*W,*T=other+b*M*4;
    std::vector<double> buf(M*W);
    double orig[W];
    for(int j=lo;j<hi;++j){
      int t=ids[j];
      const float *a=q+(t*H+h)*D,*u=qr+(t*H+h)*D;
      for(int d=0;d<W;++d){
        const float *z=k+(t-d)*D,*v=kr+(t-d)*D;
        double r[F],nx=0,lr=0,hr=0;
        for(int f=0;f<F;++f){
          r[f]=(double(u[f])*v[f]+double(u[f+F])*v[f+F])*scale;
          V[f*W+d]+=r[f];
          if(f<8)lr+=r[f];else hr+=r[f];
        }
        for(int f=32;f<D;++f)nx+=double(u[f])*v[f];
        nx*=scale;
        double y=lr+hr+nx;
        V[16*W+d]+=nx; V[17*W+d]+=y;
        buf[d]=y;
        for(int f=0;f<F;++f){
          buf[(1+f)*W+d]=y-r[f];
          buf[(24+f)*W+d]=y-r[f]+(double(a[f])*z[f]+double(a[16+f])*z[16+f])*scale;
        }
        buf[17*W+d]=lr+hr;
        buf[18*W+d]=nx+r[0]+r[7];
        buf[19*W+d]=nx+lr;
        buf[20*W+d]=nx+r[0];
        buf[21*W+d]=nx+r[7];
        buf[22*W+d]=nx;
        buf[23*W+d]=y-r[0]-r[7];
      }
      int original=0;
      for(int m=0;m<M;++m){
        double *row=buf.data()+m*W;
        int top=std::max_element(row,row+W)-row;
        if(m==0)original=top;
        double peak=row[top],den=0;
        for(int d=0;d<W;++d){row[d]=std::exp(row[d]-peak);den+=row[d];}
        double inv=1./den,tv=0,md=0;
        for(int d=0;d<W;++d){
          double u=row[d]*inv;
          if(m==0)orig[d]=u;
          P[m*W+d]+=u;tv+=std::abs(u-orig[d]);md+=d*u;
        }
        R[m*W+top]+=1.;
        T[m*4]+=tv*.5;T[m*4+1]+=top!=original;T[m*4+2]+=md;T[m*4+3]+=row[1]*inv*row[1]*inv;
      }
    }
  }
}
