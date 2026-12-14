#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cassert>
using Mask=uint64_t;
using std::vector;
static int low(Mask x){return __builtin_ctzll(x);}
static int size(Mask x){return __builtin_popcountll(x);}
struct State{
    int n,budget,steps=0,solutions=0;
    Mask left,target[64],source[64],domain[64];
    int *counts;uint8_t p[64]; vector<uint8_t> bank;
    void branch(Mask rows,Mask avail){
        if(++steps>budget)return;
        if(!rows){
            ++solutions;
            for(int i=0;i<n;i++)counts[i*n+p[i]]++;
            bank.insert(bank.end(),p,p+n);return;
        }
        int best=65,idx=-1,tie=-1;
        Mask total=0;
        for(Mask w=rows;w;w&=w-1){
            int i=low(w);
            Mask s=domain[i]&avail;
            if(!s)return;
            total|=s;
            int c=size(s),deg=size(source[i]&rows);
            if(c<best||(c==best&&deg>tie)){best=c;idx=i;tie=deg;}
        }
        if(total!=avail)return;
        rows^=1ULL<<idx;Mask nbr=source[idx]&rows;
        Mask old[64];
        for(Mask w=nbr;w;w&=w-1) old[low(w)]=domain[low(w)];
        for(Mask t=domain[idx]&avail;t;t&=t-1){
            int j=low(t);
            if(size(target[j]&avail)<size(nbr))continue;
            p[idx]=j;
            for(Mask w=nbr;w;w&=w-1)domain[low(w)]=old[low(w)]&target[j];
            branch(rows,avail^(1ULL<<j));
            if(steps>budget)return;
        }
        for(Mask w=nbr;w;w&=w-1)domain[low(w)]=old[low(w)];
    }
    int run(const uint8_t *a,const uint8_t *b,const int *prior,int *out){
        for(int i=0;i<n;i++){
            source[i]=target[i]=domain[i]=0;
            for(int j=0;j<n;j++){
                if(a[i*n+j])source[i]|=1ULL<<j;
                if(b[i*n+j])target[i]|=1ULL<<j;
            }
        }
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(size(source[i])<=size(target[j]))domain[i]|=1ULL<<j;
        bool repeat=true;
        while(repeat){
            repeat=false;
            for(int i=0;i<n;i++)for(Mask t=domain[i];t;t&=t-1){
                int j=low(t);Mask all=0;bool valid=true;
                for(Mask w=source[i];w;w&=w-1){
                    Mask s=target[j]&domain[low(w)];
                    if(!s){valid=false;break;}
                    all|=s;
                }
                if(!valid||size(all)<size(source[i])){domain[i]^=1ULL<<j;repeat=true;}
            }
        }
        branch((1ULL<<n)-1,(1ULL<<n)-1);
        if(steps>budget)return -1;
        long long maxscore=-1;
        for(int k=0;k<solutions;k++){
            auto q=&bank[k*n];
            long long score=0;
            for(int i=0;i<n;i++)score+=counts[i*n+q[i]]*(n+1)+(prior[i]==q[i]);
            if(score>maxscore){maxscore=score;std::copy(q,q+n,out);}
        }
        return solutions;
    }
};
extern "C" int posterior(int n,int limit,const uint8_t *a,const uint8_t *b,const int *prior,int *counts,int *out){
    if(n<1||n>63)return -2;
    State st;st.n=n;st.budget=limit;st.counts=counts;
    return st.run(a,b,prior,out);
}
