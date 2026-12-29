// FP32 reference Q and K, FP64 dot products and aggregates. Complete-history queries.
#include <cmath>
#include <algorithm>
#include <vector>
constexpr int NC=26, NM=22, NS=16;
constexpr double scale=0.08838834764831844055;
extern "C" void evaluate(int n,int jobs,int width,int modes,const int *ids,const int *pos,const int *tokens,const float *q,const float *k,const float *qr,const float *kr,double *sums,double *extra){
    #pragma omp parallel for schedule(dynamic,1)
    for(int u=0;u<jobs;++u){
        int lo=u*n/jobs,hi=(u+1)*n/jobs;
        double *s=sums+size_t(u)*NC*width,*e=extra+u*NM*NS;
        std::vector<double> score(width),buf(width);
        std::vector<double> parts(modes?width*18:0);
        for(int j=lo;j<hi;++j){
            int m=ids[j],w=std::min(width,pos[m]+1),nr=0;
            const float *a=q+m*128,*b=qr+m*128;
            for(int d=0;d<w;++d){
                auto c=k+(m-d)*128,t=kr+(m-d)*128;
                double *r=s+NC*d;
                double no=0,pre=0,rot=0;
                #pragma omp simd reduction(+:no)
                for(int i=32;i<128;++i)no+=double(a[i])*c[i];
                #pragma omp simd reduction(+:pre,rot)
                for(int i=0;i<16;++i){
                    double v=double(b[i])*t[i]+double(b[i+16])*t[i+16];
                    r[10+i]+=v;rot+=v;
                    pre+=double(a[i])*c[i]+double(a[i+16])*c[i+16];
                }
                r[0]++;r[1]+=score[d]=rot+no;r[2]+=pre+no;r[3]+=no;
                bool same=(d>0 && tokens[m]==tokens[m-d]);
                if(same){nr++;r[6]++;r[7]+=score[d];}
                if(modes){
                    double *p=parts.data()+18*d;
                    for(int i=0;i<16;++i)p[i]=double(b[i])*t[i]+double(b[i+16])*t[i+16];
                    p[16]=no;p[17]=pre;
                }
            }
            for(int op=0;op<std::max(1,modes);++op){
                int best=0;
                double mx=-1.e300;
                for(int d=0;d<w;++d){
                    auto val=score[d];
                    if(op){
                        auto p=parts.data()+18*d;
                        if(op==1) val-=p[16]; // drop NoPE
                        if(op==2) val=p[16]; // only NoPE
                        if(op==3) val=p[16]+p[17]; // unrotate
                        if(op==4) val-=p[7];
                        if(op==5) val-=p[6];
                        if(op>=6) val-=p[op-6];
                    }
                    buf[d]=val*scale;
                    if(val>mx){mx=val;best=d;}
                }
                double z=0;
                for(int d=0;d<w;++d)z+=buf[d]=std::exp(buf[d]-mx*scale);
                double rep=0,mean=0,p16=0,p65=0,p200=0;
                for(int d=0;d<w;++d){
                    double p=buf[d]/z;
                    bool same=d>0 && tokens[m]==tokens[m-d];
                    if(!op){
                        auto r=s+d*NC;r[4]+=p;r[5]+=(d==best);
                        if(same){r[8]+=p;r[9]+=(d==best);}
                    }
                    if(same)rep+=p;
                    mean+=p*d;if(d<=16)p16+=p;if(d>=65)p65+=p;if(d>=150&&d<=250)p200+=p;
                }
                auto r=e+op*NS;
                r[0]+=buf[0]/z;r[1]+=buf[1]/z;r[2]+=p16;r[3]+=p65;r[4]+=mean;r[5]+=rep;
                r[6]+=(best==0);r[7]+=(best==1);r[8]+=(best&&tokens[m]==tokens[m-best]);
                if(nr){r[9]++;r[10]+=buf[0]/z;r[11]+=(best==0);r[12]+=nr;}
                r[13]+=p200;r[14]+=buf[best]/z;r[15]+=w;
            }
        }
    }
}
