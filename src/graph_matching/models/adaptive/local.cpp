// Projection of a noisy regular graph onto the source graph's local edge constraints.
// Evaluate exactly how one edge changes degree, triangle and four-cycle residuals.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
using std::vector;
extern "C" int project(int n, int d, int tlo,int thi,int slo,int shi,const int* b,int* c,int cap,unsigned seed){
    int N=n*n;
    std::copy(b,b+N,c);
    vector<vector<int>> nb(n);
    vector<int> tri(N),sq(N),dt(N),ds(N),edges;
    auto dist=[](int k,int l,int h){return k<l?l-k:k>h?k-h:0;};
    auto loss=[&](int t,int s){int x=dist(t,tlo,thi),y=dist(s,slo,shi);return 2*x*x+y*y;};
    auto index=[&](int i,int j){return std::min(i,j)*n+std::max(i,j);};
    for(int step=0;step<=cap;step++){
        int total=0;
        for(int i=0;i<n;i++){
            nb[i].clear();
            for(int j=0;j<n;j++)if(c[i*n+j])nb[i].push_back(j);
            int z=int(nb[i].size())-d;total+=2*z*z;
        }
        for(int i=0;i<n;i++)for(int j:nb[i])if(i<j){
            int t=0,s=0;
            for(int v:nb[i])if(v!=j){
                t+=c[v*n+j];
                for(int w:nb[j])if(w!=i)s+=c[v*n+w];
            }
            tri[i*n+j]=t;sq[i*n+j]=s;total+=loss(t,s);
        }
        if(!total)return step;
        if(step==cap)return -1;
        int bestI=-1,bestJ=-1;float bestDelta=0.f;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            int key=i*n+j,sign=1-2*c[key],di=int(nb[i].size())-d,dj=int(nb[j].size())-d;
            if(sign>0 && (di>0||dj>0))continue;
            int delta=4*(1+sign*(di+dj));
            int t=0,s=0;
            edges.clear();
            auto modify=[&](int e,int aa,int bb){
                if(!dt[e]&&!ds[e])edges.push_back(e);
                dt[e]+=aa;ds[e]+=bb;
            };
            for(int v:nb[i])if(v!=j){
                if(c[v*n+j]){
                    ++t;modify(index(i,v),1,0);modify(index(j,v),1,0);
                }
                for(int w:nb[j])if(w!=i&&c[v*n+w]){
                    ++s;modify(index(i,v),0,1);modify(index(v,w),0,1);modify(index(j,w),0,1);
                }
            }
            delta+=sign*loss(t,s);
            for(int e:edges){
                delta+=loss(tri[e]+sign*dt[e],sq[e]+sign*ds[e])-loss(tri[e],sq[e]);
                dt[e]=ds[e]=0;
            }
            unsigned h=(unsigned(key)+unsigned(N*step))^seed;
            h=(h^(h>>16))*0x7feb352dU;h=(h^(h>>15))*0x846ca68bU;
            float cost=delta+(b[key]==c[key]?.1f:-.1f)+(h>>24)*.0001f;
            if(cost<bestDelta){bestDelta=cost;bestI=i;bestJ=j;}
        }
        if(bestI<0)return -1;
        c[bestI*n+bestJ]=c[bestJ*n+bestI]=1-c[bestI*n+bestJ];
    }
    return -1;
}
