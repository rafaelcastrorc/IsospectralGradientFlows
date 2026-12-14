// Bounded sparse edit search. Only the two observed graphs and incoming matching are available.
#include <algorithm>
#include <vector>
#include <array>
#include <cstdint>
#include <cmath>
#include <unordered_set>
#include <numeric>
using namespace std;
using U=uint64_t;
inline U mix(U x){x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
constexpr int N=260,R=8, M=1024;
struct Bucket{U key=0;int ref=0,obs=0;};
struct Hist{
 Bucket tab[M];
 inline Bucket* find(U k){
   int i=k&(M-1);
   while(tab[i].key&&tab[i].key!=k)i=(i+1)&(M-1);
   return &tab[i];
 }
};
struct Graph{
 int deg[N]={},adj[N][16];
 void add(int i,int j){adj[i][deg[i]++]=j;adj[j][deg[j]++]=i;}
 void erase(int i,int j){int k=0;while(adj[i][k]!=j)k++;adj[i][k]=adj[i][--deg[i]];}
 void del(int i,int j){erase(i,j);erase(j,i);}
 bool edge(int i,int j)const{for(int k=0;k<deg[i];k++)if(adj[i][k]==j)return 1;return 0;}
};
struct Node{float loss; U id; int bal;vector<int> moves;bool operator<(const Node& b)const{return loss<b.loss;}};
struct Plan{
 int n; Graph g; Hist h[R]; U x[R+1][N]={},y[R+1][N]={};
 float w[R];int order[N],marks[N]={},clock=0; float base;
 int mx=0, mn=100;
 void calc(bool ref){
   for(int i=0;i<n;i++)x[0][i]=mix(137);
   base=0;
   for(int r=0;r<R;r++){
     if(!ref)for(auto& t:h[r].tab)t.obs=0;
     for(int i=0;i<n;i++){
       U a=501;
       for(int k=0;k<g.deg[i];k++)a+=x[r][g.adj[i][k]];
       U v=x[r+1][i]=mix(a)|1;
       auto t=h[r].find(v);
       if(ref){t->key=v;t->ref++;}
       else if(!t->key)base+=1.25f*w[r];
       else if(++t->obs>t->ref)base+=w[r];
     }
   }
 }
 // The change in each rooted histogram only depends on the growing balls of the two endpoints.
 float loss(int i,int j,bool add,int depth){
    int e=2,b=0;order[0]=i;order[1]=j;++clock;marks[i]=marks[j]=clock;
    float val=0; Bucket* save[2*N];
    for(int r=0;r<depth;r++){
       int num=0;float cost=0;
       for(int l=0;l<e;l++){
         int v=order[l];U a=501;
         for(int k=0;k<g.deg[v];k++){
           int u=g.adj[v][k];a+=marks[u]==clock?y[r][u]:x[r][u];
         }
         if(l<2){int u=order[1-l];a+=add?y[r][u]:-y[r][u];}
         U val1=y[r+1][v]=mix(a)|1;
         U val0=x[r+1][v];
         if(val1==val0)continue;
         auto t=h[r].find(val0);
         if(!t->key)cost-=1.25f;
         else {if(t->obs-->t->ref)cost--;save[num++]=t;}
       }
       int split=num;
       for(int l=0;l<e;l++){
         int v=order[l];U val1=y[r+1][v]; if(val1==x[r+1][v])continue;
         auto t=h[r].find(val1);
         if(!t->key)cost+=1.25f;
         else{if(++t->obs>t->ref)cost++;save[num++]=t;}
       }
       for(int k=0;k<split;k++)save[k]->obs++;
       for(int k=split;k<num;k++)save[k]->obs--;
       val+=cost*w[r];
       if(r+1==depth)break;
       int a=e;
       for(int l=b;l<a;l++){
          int v=order[l];
          for(int k=0;k<g.deg[v];k++){
             int u=g.adj[v][k];if(marks[u]==clock)continue;
             marks[u]=clock;order[e++]=u;y[r+1][u]=x[r+1][u];
          }
       }
       b=a;
    }
    return val;
 }
 // Local statistics can coincide on long chains. Before stopping, compare
 // extended rooted signatures on both graphs, without exposing the hidden target.
 bool consistent(const Graph& source,int i,int j,bool plus) const {
    Graph c=g;
    if(plus)c.add(i,j);else c.del(i,j);
    U sig[2][2][N];
    for(int side=0;side<2;side++)fill_n(sig[side][0],n,mix(137));
    for(int r=0;r<2*n;r++){
       U total[2]={};
       for(int side=0;side<2;side++){
          const Graph& G=side?c:source;
          U *prev=sig[side][r%2],*next=sig[side][1-r%2];
          for(int v=0;v<n;v++){
             U a=501+prev[v]*7;
             for(int k=0;k<G.deg[v];k++)a+=prev[G.adj[v][k]];
             next[v]=mix(a);total[side]+=next[v];
          }
       }
       if(total[0]!=total[1])return false;
    }
    return true;
 }
 struct Move{float d;int i,j;bool operator<(const Move& b)const{return d<b.d;}};
 int run(int size,const uint8_t* a,const uint8_t* obs,const int* p,int width,int lim,int* out){
   n=size; Graph orig{}; int bad[N]={};int edges=0;
   for(int i=0;i<n;i++){
     for(int j=i+1;j<n;j++){
       if(a[i*n+j]){g.add(i,j);edges++;}
       if(obs[i*n+j])orig.add(i,j);
     }
     for(int j=0;j<n;j++)bad[p[i]]+=a[i*n+j]!=obs[p[i]*n+p[j]];
     mx=max(mx,g.deg[i]);mn=min(mn,g.deg[i]);
     y[0][i]=mix(137);
   }
   for(int r=0;r<R;r++)w[r]=1.f/(r+1);
   calc(true);const Graph source=g;
   vector<Node> beam={{0,0,0,{}}};
   for(int step=1;step<=2*lim;step++){
     vector<Node> pool;unordered_set<U> seen;
     for(auto &s:beam){
       g=orig;
       for(int m:s.moves){int i=m/n,j=m%n;if(obs[m])g.del(i,j);else g.add(i,j);}
       calc(false);
       float score[N]={};
       for(int i=0;i<n;i++){
         for(int r=0;r<5;r++){
           auto t=h[r].find(x[r+1][i]);
           score[i]+=(t->key?float(max(0,t->obs-t->ref))/t->obs:1.3f)*w[r];
         }
         score[i]+=.28f*min(2,bad[i]);
       }
       for(int plus=0;plus<=1;plus++){
         int bal=s.bal+(plus?1:-1);
         if(step+abs(bal)>2*lim)continue;
         vector<Move> ms;
         if(!plus){
           for(int i=0;i<n;i++)for(int k=0;k<g.deg[i];k++){
              int j=g.adj[i][k];if(i<j&&obs[i*n+j]&&g.deg[i]>mn&&g.deg[j]>mn)
              ms.push_back({loss(i,j,false,4),i,j});
           }
         }else{
            vector<int> cand;for(int i=0;i<n;i++)if(g.deg[i]<mx)cand.push_back(i);
            sort(cand.begin(),cand.end(),[&](int i,int j){return score[i]>score[j];});
            if(cand.size()>36)cand.resize(36);
            for(int u:cand)for(int v:cand)if(u<v&&!obs[u*n+v]&&!g.edge(u,v)){
               ms.push_back({loss(u,v,true,3),u,v});
            }
         }
         int cutoff=min(int(ms.size()),max(16,width*2));
         partial_sort(ms.begin(),ms.begin()+cutoff,ms.end());
         for(int k=0;k<cutoff;k++){
           auto m=ms[k]; int code=m.i*n+m.j;U id=s.id^mix(code+1);
           if(!seen.insert(id).second)continue;
           float v=base+loss(m.i,m.j,plus,R);
           Node next{v,id,bal,s.moves};next.moves.push_back(code);
           if(!bal&&v<.04f&&consistent(source,m.i,m.j,plus)){
              copy(next.moves.begin(),next.moves.end(),out);return step;
           }
           pool.push_back(std::move(next));
         }
       }
     }
     if(pool.empty())break;
     int cut=min(int(pool.size()),width);
     partial_sort(pool.begin(),pool.begin()+cut,pool.end());
     pool.resize(cut);beam.swap(pool);
   }
   return 0;
 }
};
extern "C" int restore(int n,const uint8_t* a,const uint8_t* b,const int* p,int width,int lim,int* out){
 if(n>N||n<2||width<=0||lim>12)return -1;
 for(int i=0;i<n;i++){
  int u=0,v=0;
  for(int j=0;j<n;j++){u+=a[i*n+j];v+=b[i*n+j];}
  if(u>10||v>10)return -1;
 }
 auto t=new Plan();int ans=t->run(n,a,b,p,width,lim,out);delete t;return ans;
}
