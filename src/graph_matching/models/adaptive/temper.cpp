#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
using U=uint64_t;
using namespace std;
struct Rng{
  U x;
  U get(){x^=x>>12;x^=x<<25;x^=x>>27;return x*2685821657736338717ULL;}
  int choose(int n){return ((get()>>32)*n)>>32;}
  double real(){return (get()>>11)*0x1.0p-53;}
};
struct State{
  U bits[64];int p[64];int score;
};
inline int pc(U x){return __builtin_popcountll(x);}
extern "C" int temper(int n,const uint8_t *a,const uint8_t *b,const int *initial,int ticks,int nr,U seed,int *answer,int stop){
    if(n<4||n>64||nr<2||!seed)return -1;
    Rng rng{seed};
    U x[64]={},y[64]={};int m=0;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
       x[i]|=U(a[i*n+j])<<j;
       y[i]|=U(b[i*n+j])<<j;
       m+=a[i*n+j];
    }
    m/=2;
    State s{};
    for(int i=0;i<n;i++){
        s.p[i]=initial[i];answer[i]=initial[i];
        for(int j=0;j<n;j++)s.bits[i]|=U(a[i*n+j])<<initial[j];
        s.score+=pc(s.bits[i]&y[s.p[i]]);
    }
    s.score/=2;int best=s.score;
    vector<State> copies(nr,s);vector<State*> chain(nr);
    double density=2.*m/(n*(n-1));
    double scale=sqrt(log(n)/(n*density*(1-density)*density*(1-density)));
    vector<double> inv(nr),phi(nr*132);
    for(int r=0;r<nr;r++){
       chain[r]=&copies[r];
       inv[r]=scale*(.60+1.9*r/(nr-1));
       for(int k=0;k<132;k++)phi[r*132+k]=exp(-k*inv[r]);
    }
    for(int round=0;round<ticks;round++){
       for(int r=0;r<nr;r++){
          State& q=*chain[r];
          for(int z=0;z<2*n;z++){
             int i=rng.choose(n),j=rng.choose(n);
             if(i==j)continue;
             int u=q.p[i],v=q.p[j];
             U delta=(q.bits[i]^q.bits[j])&(y[u]^y[v]);
             U flip=(1ULL<<u)|(1ULL<<v);
             delta&=~flip;
             int k=pc(delta)-2*pc(delta&~(q.bits[i]^y[u]));
             if(k<0&&rng.real()>=phi[r*132-k])continue;
             U st=x[i]^x[j];
             while(st){
                q.bits[__builtin_ctzll(st)]^=flip;
                st&=st-1;
             }
             q.score+=k;swap(q.p[i],q.p[j]);
             if(q.score>best){
                best=q.score;copy(q.p,q.p+n,answer);
                if(m-best<=stop)return m-best;
             }
          }
       }
       for(int r=round%2;r+1<nr;r+=2){
          double val=(inv[r+1]-inv[r])*(chain[r]->score-chain[r+1]->score);
          if(val>=0||rng.real()<exp(val))swap(chain[r],chain[r+1]);
       }
    }
    return m-best;
}
