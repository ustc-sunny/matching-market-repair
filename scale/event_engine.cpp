#include "certificate.h"
#include <queue>
#include <tuple>
#include <cmath>
#include <cassert>
#include <cstdint>
using namespace std;
struct Server {
    Certificate c;
    vector<double> l,u;
    vector<int> result;
    vector<double> A,B;
    bool changed(int e,double x,double y){
        if(x==l[e] && y==u[e])return false;
        if((x>0)!=(l[e]>0)||(y>0)!=(u[e]>0))return true;
        double r=c.ref[e]?c.bonus:0;
        for(int h:c.buy[c.i[e]])if(h!=e){
            double b=c.ref[h]?c.bonus:0;
            if(((x+r<=u[h]+b)!=(l[e]+r<=u[h]+b))||((y+r>=l[h]+b)!=(u[e]+r>=l[h]+b)))return true;
        }
        return false;
    }
};
extern "C" {
Server* create_server(int n,int m,int E,int* meta,int L,double* lines){
    auto s=new Server;auto &c=s->c;c.n=n;c.m=m;
    for(int e=0;e<E;e++){
        c.i.push_back(meta[4*e]);c.j.push_back(meta[4*e+1]);c.rank.push_back(meta[4*e+2]);c.ref.push_back(meta[4*e+3]);
    }
    c.init();s->l.resize(E);s->u.resize(E);
    for(int z=0;z<L;z++){s->A.push_back(lines[2*z]);s->B.push_back(lines[2*z+1]);}
    return s;
}
void free_server(Server*s){delete s;}
int solve_box(Server*s,double*box,int*answer){
    int E=s->l.size();for(int e=0;e<E;e++){s->l[e]=box[2*e];s->u[e]=box[2*e+1];}
    int why=s->c.solve(s->l,s->u,s->result);
    fill(answer,answer+E,0);
    if(why)for(int e:s->result)answer[e]=1;
    return why;
}
// t is local to a phase. All jobs of a slot are dispatched before returns.
// st columns n, mean, var, planner lo/hi, monitor lo/hi, last raw lo/hi.
void run_phase(Server*s,double*st,int*edge,int*ticks,double*y,int*delay,int total,int monitor,int*stats,int*answer,int*released,int shadow){
    int E=s->l.size(); vector<int> head(E),issued(E),need(E);
    vector<vector<int>> ix(E);
    using job=tuple<int,int,int>;
    priority_queue<job,vector<job>,greater<job>> q;
    for(int e=0;e<E;e++){s->l[e]=st[9*e+5];s->u[e]=st[9*e+6];}
    int pub=-1,why=0,pend=0,used=0,pre=0,full=0,checks=0,buf=0,peak=0,t=0;
    int peakq=0,last=0,win=-1,backlog=0;
    vector<char> arrived(total,0);
    while((used<total&&pub<0)||!q.empty()){
        int next=used<total&&pub<0?ticks[used]:INT32_MAX;
        t=q.empty()?next:min(next,get<0>(q.top()));
        while(pub<0&&used<total&&ticks[used]==t){
            int e=edge[used];assert(delay[used]>=0);
            ix[e].push_back(used);q.emplace(t+delay[used],e,used);used++;last=t;
        }
        while(!q.empty()&&get<0>(q.top())==t){
            auto [due,e,k]=q.top();q.pop();arrived[k]=1;buf++;
            double*b=st+9*e;
            while(head[e]<(int)ix[e].size()&&arrived[ix[e][head[e]]]){
                int idx=ix[e][head[e]++];pre++;buf--;released[idx]=t;
                double d=y[idx]-b[1];b[0]++;b[1]+=d/b[0];b[2]+=d*d*.25;
                double h=1e20;
                for(int j=0;j<(int)s->A.size();j++)h=min(h,s->A[j]+s->B[j]*b[2]);
                h*=2./b[0];b[7]=max(-1.,b[1]-h);b[8]=min(1.,b[1]+h);
                b[5]=max(b[5],b[7]);b[6]=min(b[6],b[8]);assert(b[5]<=b[6]);
                if(monitor&&pub<0){
                    checks++;
                    bool dirty=s->changed(e,b[5],b[6]);
                    s->l[e]=b[5];s->u[e]=b[6];
                    if(dirty||shadow){
                        full+=dirty;
                        why=s->c.solve(s->l,s->u,s->result);
                        assert(dirty||!why);
                        if(why){
                            pub=t;pend=q.size();backlog=buf;win=idx;
                            fill(answer,answer+E,0);
                            for(int h:s->result)answer[h]=1;
                        }
                    }
                }
            }
        }
        peak=max(peak,buf);peakq=max(peakq,(int)q.size());
    }
    assert(pre==used&&!buf);
    for(int e=0;e<E;e++)if(head[e]){
        double*b=st+9*e;b[3]=max(b[3],b[7]);b[4]=min(b[4],b[8]);
        assert(b[3]<=b[4]&&b[5]>=b[3]&&b[6]<=b[4]);
    }
    // pend at the end of the round excludes those still queued but due now.
    if(pub>=0){pend=0;for(int k=0;k<used;k++)pend+=(ticks[k]+delay[k]>pub);}
    int out[]={pub,t,used,pend,checks,full,peak,peakq,why,last,win,backlog};
    copy(out,out+12,stats);
}
}
