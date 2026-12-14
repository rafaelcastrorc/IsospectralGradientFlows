// A bounded permutation update. Each swap's edge gain is evaluated exactly.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" int exchanges(int n, const float *a, const float *b, const float *trust,
                          int *order, float strength, int iters, unsigned seed) {
    int N=n*n;
    std::vector<int> p(order,order+n),tabu(N,-1),h(N),c(N),s(N),delta(n);
    std::vector<float> prior(N);
    int edges=0;
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){
        int k=i*n+j;
        c[k]=int(b[p[i]*n+p[j]]);
        s[k]=int(a[k]);
        edges+=c[k]*s[k];
    }
    for(int i=0;i<n;i++) for(int k=0;k<n;k++) if(s[i*n+k])
        for(int j=0;j<n;j++)h[i*n+j]+=c[k*n+j];
    int best=edges/2,now=best;
    for(int t=0;t<iters;t++){
        float value=-1e20f; int u=-1,v=-1,change=0;
        float weight=strength*std::min(1.f,2.f*(iters-t)/iters);
        for(int i=0;i<n;i++){
            int ii=i*n,pi=p[i];
            float iiScore=trust[ii+pi];
            for(int j=i+1;j<n;j++){
                int jj=j*n,pj=p[j];
                int gain=h[ii+j]+h[jj+i]-h[ii+i]-h[jj+j]+2*s[ii+j]*c[ii+j];
                if(now+gain<=best && (tabu[ii+pj]>t || tabu[jj+pi]>t))continue;
                float merit=gain+weight*(trust[ii+pj]+trust[jj+pi]-iiScore-trust[jj+pj]);
                if(merit>=value-.0001f){
                    unsigned r=seed ^ unsigned(ii+j+N*t);
                    r=(r^(r>>16))*0x7feb352dU;r=(r^(r>>15))*0x846ca68bU;
                    merit+=.000095f*((r>>8)*(1.f/16777216.f));
                    if(merit>value){value=merit;u=i;v=j;change=gain;}
                }
            }
        }
        if(u<0)break;
        int tenure=std::min(n-2,3+int(std::sqrt(n))+(t%4));
        tabu[u*n+p[u]]=tabu[v*n+p[v]]=t+tenure;
        std::swap(p[u],p[v]);now+=change;
        if(now>best){best=now;std::copy(p.begin(),p.end(),order);}
        for(int k=0;k<n;k++){
            std::swap(c[k*n+u],c[k*n+v]);std::swap(h[k*n+u],h[k*n+v]);
        }
        for(int k=0;k<n;k++)delta[k]=c[v*n+k]-c[u*n+k];
        for(int i=0;i<n;i++){
            int d=s[i*n+u]-s[i*n+v];
            if(d)for(int k=0;k<n;k++)h[i*n+k]+=d*delta[k];
        }
        for(int k=0;k<n;k++)std::swap(c[u*n+k],c[v*n+k]);
    }
    return best;
}
