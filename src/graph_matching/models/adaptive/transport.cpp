// CPU forward pass of the learned cycle-conditioned flow.
#include <algorithm>
#include <vector>
#include <cmath>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
using namespace std;
using Mat=vector<float>;
using Links=vector<vector<int>>;
void logs(Mat& x){
  int n=x.size();
#ifdef __APPLE__
  vvlogf(x.data(),x.data(),&n);
#else
  for(float& v:x)v=logf(v);
#endif
}
void exps(Mat& x){
  int n=x.size();
#ifdef __APPLE__
  vvexpf(x.data(),x.data(),&n);
#else
  for(float& v:x)v=expf(v);
#endif
}
void transpose(int n,Mat& x,Mat& y){
#ifdef __APPLE__
  vDSP_mtrans(x.data(),1,y.data(),1,n,n);
#else
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)y[j*n+i]=x[i*n+j];
#endif
}
static void add(float* __restrict a,const float* __restrict b,int n){
    for(int j=0;j<n;j++)a[j]+=b[j];
}
static void mul(int n,const Links& h,Mat& x,Mat& y){
   fill(y.begin(),y.end(),0);
   for(int i=0;i<n;i++)for(int v:h[i])add(&y[i*n],&x[v*n],n);
}
static void adjust(int n,Mat& x,Mat& sums,bool center=false){
   fill(sums.begin(),sums.end(),1.e-10f);
   for(int i=0;i<n;i++)add(sums.data(),&x[i*n],n);
   if(center){
     for(float& v:sums)v/=n;
     for(int i=0;i<n;i++)for(int j=0;j<n;j++)x[i*n+j]-=sums[j];
   }else{
     for(float& v:sums)v=1.f/v;
     for(int i=0;i<n;i++){
       float *p=&x[i*n],v=1.e-10f;
       for(int j=0;j<n;j++){p[j]*=sums[j];v+=p[j];}
       v=1.f/v;
       for(int j=0;j<n;j++)p[j]*=v;
     }
   }
}
extern "C" int run(int n,int steps,float d,const float* x,const float* y,const float* base,const float* W,float* out){
   int t=n*n;
   Mat p(base,base+t),old(t),z(t),msg(t),rev(t),conv(t),u(t),v(t),a(t),b(t),h(n),sums(n);
   Links left(n),right(n);
   for(int i=0;i<n;i++){
     for(int j=0;j<n;j++){
       if(x[i*n+j])left[i].push_back(j);
       if(y[i*n+j])right[i].push_back(j);
     }
     h[i]=float(n)/max(1,(int)right[i].size());
   }
   for(int r=0;r<steps;r++){
     const float* w=W+10*r;
     for(float &q:p)q=min(20.f,max(q,-15.f));
     exps(p);
     for(int m=0;m<4;m++)adjust(n,p,sums);
     if(r==steps-1)break;
     transpose(n,p,a);mul(n,right,a,b);transpose(n,b,msg);
     for(int i=0;i<n;i++)for(int j=0;j<n;j++)msg[i*n+j]*=h[j];
     mul(n,left,msg,conv);
     for(float& q:msg)q=.22f+.78f*q;
     logs(msg);mul(n,left,msg,u);
     mul(n,left,p,rev);
     for(float& q:rev)q=.22f+(.78f*n/d)*q;
     logs(rev);transpose(n,rev,a);mul(n,right,a,b);transpose(n,b,v);
     adjust(n,u,sums,true);adjust(n,v,sums,true);
     for(int i=0;i<t;i++){a[i]=p[i]*n+.1f;b[i]=conv[i]/d+.1f;}
     logs(a);logs(b);
     float scale=logf(n);
     for(int i=0;i<t;i++){
       p[i]=w[9]*(w[0]*base[i]+w[1]*u[i]+w[2]*v[i]+w[3]*a[i]+w[4]*old[i]+w[5]*z[i]+w[6]*b[i]+w[7]*min(4.f,max(-1.f,conv[i]/d-1.f))+w[8]*scale*p[i]);
     }
     old.swap(z);z.swap(a);
   }
   copy(p.begin(),p.end(),out);return 0;
}
