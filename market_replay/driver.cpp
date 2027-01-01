// Connected-market replay. C++17, no -ffast-math or -DNDEBUG.
// The evaluator passes the reference allocation but never passes its target to repair.
#include "certificate.h"
#include "pack.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <sstream>
#include <tuple>
#include <vector>
#include <sys/resource.h>
#ifdef NDEBUG
#error Build with assertions enabled.
#endif
using namespace std;
using U=uint64_t;
using VI=vector<int>;
using VD=vector<double>;
double cpu(){return double(clock())/CLOCKS_PER_SEC;}
U mix(U x){
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return x^(x>>31);
}
struct Stream {
    U x=0;
    int operator()(){
        U y;
        do y=mix(x+=UINT64_C(0x9e3779b97f4a7c15));while(y<U(-30)%30);
        return int(y%30);
    }
};
struct Digest{
    U x=0,y=0;
    void add(U a){x=mix(x+a+1);y=(y^a)*UINT64_C(1099511628211)+1;}
    string str()const{ostringstream w;w<<hex<<setfill('0')<<setw(16)<<x<<setw(16)<<y;return w.str();}
};
template<class T> void vec(ostream&o,const vector<T>&v){
    o<<'[';for(size_t i=0;i<v.size();i++){if(i)o<<',';o<<v[i];}o<<']';
}
struct Grid{
    double A[16],B[16];
    void init(int E){
        double h=log(2.*E*2*16/.01);
        double L[]={.999,.99,.97,.9,.75};
        for(int k=0;k<16;k++){
            double v=k<5?L[k]:ldexp(1.,4-k);
            A[k]=h/v;B[k]=(-log1p(-v)-v)/v;
        }
    }
    double radius(int n,double w,int &ix)const{
        double best=A[ix]+B[ix]*w;
        while(ix<15){
            double next=A[ix+1]+B[ix+1]*w;
            if(next>=best)break;
            ++ix;best=next;
        }
        return best*(2./n);
    }
};
struct Stat{
    int count=0,ix=0,issued=0;
    double mean=0,W=0,l=-1,h=1;
    void observe(double y){double d=y-mean; mean+=d/(++count); W+=.25*d*d;}
    void interval(const Grid& g){
        double r=g.radius(count,W,ix);
        l=max(-1.,mean-r);h=min(1.,mean+r);
    }
};
struct Trial{int due,k,batch;};
struct Pool{
    array<double,30> y;
    array<int,30> d; array<long long,30> ns;
    Stream prior,future;
};
struct Experiment {
    Certificate c;
    int n,m,E,b,q,cap,history,overlap,online,reset,detail;
    int maxlag=0,changed=0;
    VI known,version;
    vector<Pool> pool;
    vector<Stat> st;
    Grid grid;
    VD L,H,ml,mh,bonus;
    VI ans,base,issued,committed;
    vector<deque<Trial>> queue;
    using Bucket=vector<pair<int,int>>;
    vector<Bucket> events;
    ofstream log,trace,tests;
    ofstream observer{"observe.txt"};
    int tick=0,pub=-1,why=0,total=0,pending=0,peak=0,at_pub=0,pend_pub=0;
    int canceled=0,phases=0,last=0,checks=0,full=0,flips=0,candidates=0,plan_checks=0;
    int left_peak=0,right_peak=0,stop_tick=-1,stop_pending=0,stop_pub=-1;
    int pre=0,stop_pre=0,checked_pre=-1,first_check=0,at_issue=0;
    int last_check_at=-1,stop_why=0,last_complete=0;
    int history_total=0;
    VI loadI,loadJ;
    double cand_cpu=0,verify_cpu=0,hist_cpu=0,controller=0;
    long long fit=0;
    string stop;
    Digest issues,releases;
    void read_input(){
        cin>>n>>m>>E>>b>>q>>cap>>history>>overlap>>online>>reset>>detail;
        assert(n>0&&m==2*n&&E>0&&b>=1&&b<=8&&q>0&&cap>0);
        grid.init(E);
        c.n=n;c.m=m;c.quota=b;
        known.resize(E);version.resize(E);pool.resize(E);st.resize(E);
        L.resize(E);H.resize(E);ml.resize(E);mh.resize(E);bonus.resize(E);
        for(int e=0;e<E;e++){
            int i,j,rank,ref,ver;double old;U hseed,fseed;
            cin>>i>>j>>rank>>ref>>ver>>old>>hseed>>fseed;
            assert(cin&&i>=0&&i<n&&j>=0&&j<m);
            c.i.push_back(i);c.j.push_back(j);c.rank.push_back(rank);c.ref.push_back(ref);
            version[e]=ver; changed+=ver; known[e]=!ver&&history<0;
            bonus[e]=ref?.005:0;pool[e].prior.x=hseed;pool[e].future.x=fseed;
            if(known[e]){st[e].mean=old;st[e].l=st[e].h=old;}
            for(int k=0;k<30;k++){
                cin>>pool[e].y[k]>>pool[e].d[k]>>pool[e].ns[k];
                assert(cin&&abs(pool[e].y[k])<=1&&pool[e].d[k]>=0);
                maxlag=max(maxlag,pool[e].d[k]);
            }
        }
        c.init();queue.resize(E);events.resize(maxlag+1);loadI.resize(n);loadJ.resize(m);
        base.resize(E);committed.resize(E);
        log.open("stages.jsonl");tests.open("verifier.jsonl");if(detail)trace.open("trace.txt");
        double t=cpu();ofstream init("initial.tsv");
        init<<setprecision(17);
        for(int e=0;e<E;e++){
            auto &s=st[e];
            if(!version[e]&&history>0){
                auto &p=pool[e];
                for(int k=0;k<history;k++)s.observe(p.y[p.prior()]);
                s.interval(grid);history_total+=history;
            }
            init<<s.count<<' '<<s.mean<<' '<<s.W<<' '<<s.l<<' '<<s.h<<'\n';
            if(reset){s=Stat();known[e]=0;}
            L[e]=ml[e]=s.l;H[e]=mh[e]=s.h;
            committed[e]=base[e]=s.count;
        }
        init.close();hist_cpu=cpu()-t;
    }
    // Serial DA with buyer requeue, equivalent to the simultaneous trace in allocation
    // and set of proposals. Only the final rejected/held proposal set enters Overlap.
    VI da(const VD& w,VI *tried=nullptr)const{
        vector<VI> prefs(n),held(m);VI used(n);
        deque<int> todo;
        for(int i=0;i<n;i++){
            auto &p=prefs[i];
            for(int e:c.buy[i])if(w[e]>0)p.push_back(e);
            sort(p.begin(),p.end(),[&](int a,int d){
                double x=w[a]+bonus[a],y=w[d]+bonus[d];return x!=y?x<y:a>d;
            });
            todo.push_back(i);
        }
        while(!todo.empty()){
            int i=todo.front();todo.pop_front();
            auto &p=prefs[i];
            while(used[i]<b&&!p.empty()){
                int e=p.back();p.pop_back();++used[i]; if(tried)tried->push_back(e);
                auto &z=held[c.j[e]];
                z.push_back(e);
                if((int)z.size()>b){
                    auto it=max_element(z.begin(),z.end(),[&](int a,int d){return c.rank[a]<c.rank[d];});
                    int k=c.i[*it];z.erase(it);--used[k]; if(k!=i)todo.push_back(k);
                }
            }
        }
        VI sol;
        for(auto&v:held)sol.insert(sol.end(),v.begin(),v.end());
        sort(sol.begin(),sol.end());return sol;
    }
    VI screen(){
        VI active;
        if(overlap){
            VD w(E);VI tried;vector<char> selected(E);
            for(int e=0;e<E;e++){
                w[e]=max(L[e],min(st[e].mean,H[e]));
                selected[e]=L[e]<=0&&H[e]>0;
            }
            da(w,&tried);
            for(int e:tried)for(int h:c.buy[c.i[e]])if(e!=h&&H[h]>0 &&
              L[e]+bonus[e]<=H[h]+bonus[h] && L[h]+bonus[h]<=H[e]+bonus[e])
                selected[e]=selected[h]=1;
            for(int e=0;e<E;e++)if(selected[e])active.push_back(e);
        }else{
            vector<VI> todo(n),held(m);
            VI used(n);
            for(int e=0;e<E;e++)if(H[e]>0)todo[c.i[e]].push_back(e);
            while(true){
                VI next;
                for(int i=0;i<n;i++){
                    int f=b-used[i];auto &z=todo[i];
                    if(!f||z.empty())continue;
                    VI must,maybe;
                    for(int e:z){
                        int p=0,d=0;
                        for(int h:z)if(h!=e){
                            p+=L[h]>0 && L[h]+bonus[h]>H[e]+bonus[e];
                            d+=H[h]+bonus[h]>=L[e]+bonus[e];
                        }
                        if(L[e]>0&&d<f){assert(p<f);must.push_back(e);}
                        else if(p<f)maybe.push_back(e);
                    }
                    if((int)must.size()<min(f,int(z.size()))){
                        assert(!maybe.empty());
                        active.insert(active.end(),maybe.begin(),maybe.end());
                    }else{
                        next.insert(next.end(),must.begin(),must.end());
                        for(int e:must)z.erase(find(z.begin(),z.end(),e));
                    }
                }
                if(!active.empty()||next.empty())break;
                for(int e:next){
                    ++used[c.i[e]];auto &z=held[c.j[e]];
                    z.push_back(e);
                    if((int)z.size()>b){
                        auto it=max_element(z.begin(),z.end(),[&](int a,int d){return c.rank[a]<c.rank[d];});
                        --used[c.i[*it]];z.erase(it);
                    }
                }
            }
        }
        observer << "S " << tick;
        for (int e:active) observer << ' ' << e;
        observer << '\n';
        if(detail){trace<<"S";for(int e:active)trace<<' '<<e;trace<<'\n';}
        return active;
    }
    void publish(int code,const VI& x){
        assert(pub<0&&code>0);
        pub=tick;why=code;ans=x;at_pub=total;
    }
    void boundary(const char* label){
        if(pub>=0||checked_pre==pre)return;
        VI x;
        int z=c.solve(L,H,x);
        plan_checks++;
        if(z)publish(z,x);
        if(!pre&&pub<0){
            z=c.solve(ml,mh,x);full++;
            if(z)publish(z,x);
        }
        if(pub>=0||!online)return;
        midpoint(label);
    }
    void midpoint(const char* label){
        if(!online||checked_pre==pre||pub>=0)return;
        checked_pre=pre;++candidates;
        double t0=cpu();
        VD w(E);for(int e=0;e<E;e++)w[e]=(ml[e]+mh[e])*.5;
        VI x=da(w);
        double t1=cpu();
        bool valid=c.candidate(ml,mh,x);
        double t2=cpu();cand_cpu+=t1-t0;verify_cpu+=t2-t1;
        tests<<setprecision(12)<<"{\"tick\":"<<tick<<",\"location\":\""<<label<<"\",\"issued\":"<<total
             <<",\"prefixes\":"<<pre<<",\"release_digest\":\""<<releases.str()<<"\",\"candidate_cpu_s\":"<<t1-t0
             <<",\"verification_cpu_s\":"<<t2-t1<<",\"accepted\":"<<valid<<",\"exit\":"<<c.reason
             <<",\"arcs\":"<<c.arcs<<",\"candidate\":";
        vec(tests,x);tests<<"}\n";
        if(valid)publish(4,x);
    }
    int changed_pred(int e,double oldlo,double oldhi)const{
        double lo=ml[e],hi=mh[e];
        if(lo==oldlo&&hi==oldhi)return 0;
        int d=((lo>0)!=(oldlo>0))+((hi>0)!=(oldhi>0));
        for(int h:c.buy[c.i[e]])if(e!=h){
            double a=ml[h]+bonus[h],b=mh[h]+bonus[h];
            d+=((oldlo+bonus[e]<=b)!=(lo+bonus[e]<=b));
            d+=((oldhi+bonus[e]>=a)!=(hi+bonus[e]>=a));
        }
        return d;
    }
    void release(int e,const Trial& a){
        auto &s=st[e];
        s.observe(pool[e].y[a.batch]);s.interval(grid);
        assert(s.count-base[e]==a.k);
        double lo=ml[e],hi=mh[e];ml[e]=max(lo,s.l);mh[e]=min(hi,s.h);
        assert(ml[e]<=mh[e]);
        ++pre;
        releases.add((U(tick)<<32)^U(e));releases.add(a.k);
        if(detail)trace<<"R "<<tick<<' '<<e<<' '<<a.k<<' '<<a.batch<<'\n';
        if(pub>=0)return;
        ++checks;int d=changed_pred(e,lo,hi);flips+=d;
        if(d||detail){
            VI x;int z=c.solve(ml,mh,x);
            if(d)++full;
            assert(!z||d);
            if(z)publish(z,x);
        }
    }
    void arrivals(){
        auto &bucket=events[tick%(maxlag+1)];
        sort(bucket.begin(),bucket.end());
        for(auto [e,k]:bucket){
            --pending;
            auto &v=queue[e];
            // A nondelivered predecessor prevents all later reports from contributing.
            while(!v.empty()&&(v.front().due<tick||(v.front().due==tick&&v.front().k<=k))){
                release(e,v.front());v.pop_front();
            }
        }
        bucket.clear();
        if(pub==tick)pend_pub=pending;
    }
    bool issue(const VI& slot){
        ++tick;int prev=-1;
        for(int e:slot){
            if(total==cap)break;
            assert(e>prev);prev=e;
            ++loadI[c.i[e]];++loadJ[c.j[e]];
            assert(loadI[c.i[e]]<=q&&loadJ[c.j[e]]<=q&&!known[e]);
            int k=++st[e].issued;
            if (k==1) observer << "F " << e << ' ' << tick << ' ' << phases << '\n';
            int j=pool[e].future(),d=pool[e].d[j],due=tick+d;
            fit+=pool[e].ns[j];
            queue[e].push_back({due,k,j});
            events[due%(maxlag+1)].emplace_back(e,k);++pending;++total;
            issues.add((U(tick)<<32)^U(e));issues.add((U(k)<<16)^U(j));issues.add(d);
            if(detail)trace<<"I "<<tick<<' '<<e<<' '<<k<<' '<<j<<' '<<due<<'\n';
        }
        for(int e:slot){loadI[c.i[e]]=0;loadJ[c.j[e]]=0;}
        peak=max(peak,pending);last=tick;arrivals();
        if(total==cap){
            // An exhausted budget allows a stop-time check, then a drain-only continuation.
            if(pub<0 && pending>0)midpoint("issue_cap");
            stop_tick=tick;stop_pending=pending;stop_pre=pre;stop_pub=pub;
        }
        if(pub==tick)pend_pub=pending;
        return total<cap&&pub<0;
    }
    void run(){
        Pack pack{n,m,q,c.i,c.j};
        double begin=cpu();
        boundary("entry");
        while(pub<0&&total<cap){
            VI active=screen();
            int floor=INT32_MAX;
            for(int e:active)if(!known[e])floor=min(floor,st[e].count);
            if(floor==INT32_MAX){stop="no_unknown_candidate";break;}
            int z=1;while(z<=floor)z*=2;
            Pack::Demand dem;long long planned=0;
            for(int e:active)if(!known[e]&&st[e].count<z){
                int k=z-st[e].count;dem.emplace_back(e,k);planned+=k;
            }
            assert(planned>0);
            int left,right;int t=pack.length(dem,left,right);
            left_peak=max(left_peak,left);right_peak=max(right_peak,right);
            ++phases;
            int prev=total,t0=tick;
            if(detail)trace<<"B "<<phases<<' '<<t0<<' '<<z<<' '<<t<<'\n';
            auto send=[&](const VI& v){return issue(v);};
            pack.emit(dem,t,send);
            int used=total-prev,at_stop=pending;
            bool finished=used==planned;
            assert(used>0&&used<=planned);
            assert(finished?(tick==t0+t):(total==cap||pub>=0));
            if(pub>=0)canceled=int(planned-used);
            while(pending){tick++;arrivals();}
            assert(total==pre);
            for(int e=0;e<E;e++){
                auto &s=st[e];
                assert(queue[e].empty()&&s.count-base[e]==s.issued);
                if(finished || total<cap){
                    if(committed[e]<s.count){
                        L[e]=max(L[e],s.l);H[e]=min(H[e],s.h);committed[e]=s.count;
                        assert(L[e]<=ml[e]&&H[e]>=mh[e]);
                    }
                }
            }
            if(finished)last_complete=phases;
            if(pub<0){
                if(finished)boundary("drain");
                else {assert(total==cap);midpoint("cap_drain");}
            }
            if(total==cap && stop_tick==tick)stop_pub=pub;
            log<<"{\"phase\":"<<phases<<",\"level\":"<<z<<",\"issued\":"<<used<<",\"planned\":"<<planned
               <<",\"start\":"<<t0<<",\"last_launch\":"<<last<<",\"last_return\":"<<tick<<",\"pending_at_last\":"<<at_stop
               <<",\"planned_rounds\":"<<t<<",\"buyer_load\":"<<left<<",\"provider_load\":"<<right<<",\"complete\":"<<finished
               <<",\"candidate_count\":"<<active.size()<<",\"publish\":"<<pub<<",\"why\":"<<why
               <<",\"launch_digest\":\""<<issues.str()<<"\",\"release_digest\":\""<<releases.str()<<"\",\"demand\":[";
            bool first=true;
            for(auto [e,k]:dem){if(!first)log<<',';first=false;log<<'['<<e<<','<<k<<']';}
            log<<"]}\n"; if(detail)trace<<"D "<<tick<<' '<<pub<<' '<<why<<'\n';
        }
        if(stop.empty())stop=pub>=0?"published":"new_issue_cap";
        controller=cpu()-begin;
        assert(total<=cap&&pending==0&&pre==total);
        long long maxflips=2*E;
        for(auto& v:c.buy)maxflips+=(long long)v.size()*(v.size()-1);
        assert(flips<=maxflips);
    }
    void write(){
        ofstream ledger("final.tsv");
        ledger<<setprecision(17);
        for(int e=0;e<E;e++){
            auto &s=st[e];
            ledger<<s.count<<' '<<s.mean<<' '<<s.W<<' '<<L[e]<<' '<<H[e]<<' '<<ml[e]<<' '<<mh[e]
                  <<' '<<s.l<<' '<<s.h<<' '<<committed[e]<<' '<<s.issued<<' '<<known[e]<<'\n';
        }
        rusage usage;getrusage(RUSAGE_SELF,&usage);
        cout<<setprecision(15)<<"{\"answer\":";vec(cout,ans);
        cout<<",\"new_trials\":"<<total<<",\"t_publish_raw\":"<<pub<<",\"last_round\":"<<tick
            <<",\"last_launch\":"<<last<<",\"issued_at_publish\":"<<at_pub<<",\"pending_at_publish\":"<<pend_pub
            <<",\"peak_pending\":"<<peak<<",\"canceled_unissued\":"<<canceled<<",\"phases\":"<<phases
            <<",\"complete_phases\":"<<last_complete<<",\"planner_checks\":"<<plan_checks<<",\"monitor_checks\":"<<checks
            <<",\"full_checks\":"<<full<<",\"predicate_flips\":"<<flips<<",\"candidate_checks\":"<<candidates
            <<",\"verification_cpu_s\":"<<verify_cpu<<",\"candidate_cpu_s\":"<<cand_cpu<<",\"controller_cpu_s\":"<<controller
            <<",\"history_cpu_s\":"<<hist_cpu<<",\"prior_trials\":"<<history_total
            <<",\"stop_reason\":\""<<stop<<"\",\"proof_code\":"<<why
            <<",\"trace_hash\":\""<<issues.str()<<"\",\"release_hash\":\""<<releases.str()
            <<"\",\"cap_tick\":"<<stop_tick<<",\"cap_pending\":"<<stop_pending<<",\"cap_prefixes\":"<<stop_pre
            <<",\"cap_publish\":"<<stop_pub<<",\"peak_buyer_demand\":"<<left_peak<<",\"peak_provider_demand\":"<<right_peak
            <<",\"peak_rss_mib\":"<<usage.ru_maxrss/1024.<<",\"fit_duration_ns\":"<<fit<<"}\n";
    }
};
int main(int argc, char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    Experiment engine;
    engine.read_input();
    if (argc==2 && string(argv[1])=="--entry-only") engine.boundary("entry");
    else if (argc==1) engine.run();
    else return 2;
    engine.write();
    return 0;
}
