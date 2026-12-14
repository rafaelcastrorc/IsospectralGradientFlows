#include <cmath>
#include <algorithm>
extern "C" void apply_net(int count, const float *x, const float *r, const float *h,
    const float *margin, const float *deg, const float *diff, const float *dens,
    const float *w, const float *bias, const float *last, float *out){
    for(int k=0;k<count;k++) out[k]=0;
    for(int j=0;j<10;j++){
        const auto *p=w+j*7;
        for(int k=0;k<count;k++){
            float z=bias[j]+p[0]*x[k]+p[1]*r[k]+p[2]*h[k]+p[3]*margin[k]+p[4]*deg[k]+p[5]*diff[k]+p[6]*dens[k];
            out[k]+=last[j]*z/(1.f+std::exp(-z));
        }
    }
}
