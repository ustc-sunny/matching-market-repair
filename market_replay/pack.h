#pragma once
// Integer bisection of a feasible fractional circulation, as in quota_pack.py.
// Capacity q applies separately at every endpoint, never to an edge.
#include <vector>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <limits>
#include <queue>
#include <utility>
#include <cstdlib>
struct Flow {
    struct Arc {int v,k,c;};
    std::vector<std::vector<Arc>> g;
    std::vector<int> dist,at;
    explicit Flow(int n):g(n),dist(n),at(n){}
    int arc(int u,int v,int cap){
        int k=g[u].size(),z=g[v].size();
        g[u].push_back({v,z,cap});g[v].push_back({u,k,0});return k;
    }
    int send(int u,int dst,int a){
        if(u==dst)return a;
        for(int &j=at[u];j<(int)g[u].size();j++){
            auto &e=g[u][j];
            if(e.c<=0||dist[e.v]!=dist[u]+1)continue;
            int d=send(e.v,dst,std::min(a,e.c));
            if(d){e.c-=d;g[e.v][e.k].c+=d; return d;}
        }
        return 0;
    }
    int solve(int src,int dst){
        int z=0;
        while(true){
            std::fill(dist.begin(),dist.end(),-1);dist[src]=0;
            std::queue<int> todo;todo.push(src);
            while(!todo.empty()){
                int i=todo.front();todo.pop();
                for(auto &e:g[i])if(e.c&&dist[e.v]<0){
                    dist[e.v]=dist[i]+1;todo.push(e.v);
                }
            }
            if(dist[dst]<0)break;
            std::fill(at.begin(),at.end(),0);
            while(int r=send(src,dst,std::numeric_limits<int>::max()))z+=r;
        }
        return z;
    }
};
struct Pack {
    using Demand=std::vector<std::pair<int,int>>;
    using Slot=std::vector<int>;
    int n,m,q;
    const std::vector<int> &I,&J;
    int length(const Demand& demand,int& left,int& right) const{
        std::vector<int>a(n),b(m);int t=0;
        for(auto [e,x]:demand){
            t=std::max(t,x);a[I[e]]+=x;b[J[e]]+=x;
        }
        left=*std::max_element(a.begin(),a.end());
        right=*std::max_element(b.begin(),b.end());
        return std::max(t,(std::max(left,right)+q-1)/q);
    }
    void bisect(const Demand& D,int t,Demand& L,Demand& R) const{
        int h=t/2,s=n+m,z=s+1,src=z+1,dst=src+1;
        Flow f(dst+1);
        std::vector<int>a(n),b(m),delta(z+1),x,slot;
        auto divarc=[&](int u,int v,int load){
            long long y=(long long)load*h;
            int base=y/t;
            delta[u]-=base;delta[v]+=base;
            int j=y%t?f.arc(u,v,1):-1;
            return std::make_pair(base,j);
        };
        int total=0;
        for(auto [e,k]:D){
            auto [base,id]=divarc(I[e],n+J[e],k);
            x.push_back(base);slot.push_back(id);
            a[I[e]]+=k;b[J[e]]+=k;total+=k;
        }
        for(int i=0;i<n;i++)if(a[i])divarc(s,i,a[i]);
        for(int j=0;j<m;j++)if(b[j])divarc(n+j,z,b[j]);
        divarc(z,s,total);
        int want=0;
        for(int i=0;i<=z;i++){
            if(delta[i]>0){f.arc(src,i,delta[i]);want+=delta[i];}
            if(delta[i]<0)f.arc(i,dst,-delta[i]);
        }
        int got=f.solve(src,dst);assert(got==want);
        for(size_t j=0;j<D.size();j++){
            auto [e,k]=D[j];int w=x[j];
            if(slot[j]>=0)w+=1-f.g[I[e]][slot[j]].c;
            assert(w<=h&&k>=w&&k-w<=t-h);
            if(w)L.emplace_back(e,w);
            if(k>w)R.emplace_back(e,k-w);
        }
    }
    // At most 32,768 IDs cached at a time per recursion depth. Large blocks
    // are streamed recursively, so no planned suffix is charged in advance.
    template<class F>
    bool emit(const Demand& D,int t,F& call) const{
        assert(t>0 && !D.empty());
        if(t==1){
            Slot v; v.reserve(D.size());
            for(auto [e,k]:D){assert(k==1);v.push_back(e);}
            return call(v);
        }
        int f=t; long long total=0;
        for(auto [e,k]:D){f=std::gcd(f,k);total+=k;}
        if(f>1){
            Demand sub;
            for(auto [e,k]:D)sub.emplace_back(e,k/f);
            if(total/f<=32768){
                std::vector<Slot> V;
                Buffer buf{V};
                emit(sub,t/f,buf);
                for(int k=0;k<f;k++)for(auto& v:V)if(!call(v))return false;
            }else{
                for(int k=0;k<f;k++)if(!emit(sub,t/f,call))return false;
            }
            return true;
        }
        Demand L,R;bisect(D,t,L,R);
        return emit(L,t/2,call)&&emit(R,t-t/2,call);
    }
    struct Buffer{
        std::vector<Slot>& slots;
        bool operator()(const Slot& slot){slots.push_back(slot);return true;}
    };
};
