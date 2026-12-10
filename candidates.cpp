#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <queue>
#include <string>
#include <array>
#include <mutex>
#include <thread>
using namespace std;

struct Item {int id, group, loc;};
struct Event {int u, i, t, e;};
struct Query {int u, i, t;};
struct Stat {int v=0,f=0,m=0,v1=0,m7=0,m1=0,v6=0,f7=0,last=-3000000;};
struct Neighbor {int i; float score, contact;};
struct Cand {float a=0, ac=0, p=0, pc=0; int v=0,f=0,last=-3000000, first=-3000000, last_f=-3000000, last_v=-3000000, v1=0,v6=0,f1=0;};
constexpr int NF=36;
constexpr int DAY=86400;
template<class T> vector<T> readbin(string path) {
    ifstream f(path,ios::binary|ios::ate); if(!f) throw runtime_error(path);
    auto n=f.tellg(); vector<T> v(n/sizeof(T)); f.seekg(0); f.read((char*)v.data(),n); return v;
}
float logn(float x){return log1p(max(0.f,x));}
uint64_t loc_key(int g,int l){return ((uint64_t)(uint32_t)g<<32)|(uint32_t)l;}
using Top=priority_queue<pair<float,int>,vector<pair<float,int>>,greater<pair<float,int>>>;
void keep(Top &h,float s,int i,int k) {
    if((int)h.size()<k) h.emplace(s,i);
    else if(make_pair(s,i)>h.top()){h.pop();h.emplace(s,i);}
}
vector<int> unpack(Top &h) {
    vector<int> v; while(!h.empty()){v.push_back(h.top().second);h.pop();}
    reverse(v.begin(),v.end());return v;
}
class Generator {
    const vector<Item>& items;
    const vector<Event>& ev;
    int cut;
    vector<Stat> stats;
    vector<int> offsets, inverted;
    vector<vector<int>> group_top;
    unordered_map<uint64_t,vector<int>> loc_top;
    array<unordered_map<int,vector<Neighbor>>,64> caches;
    array<mutex,64> cache_locks;
    float popularity(int i) const {
        auto &s=stats[i];
        float age=max(0,cut-s.last)/(float)DAY;
        return (s.v1+2.5f*s.m7+0.12f*s.v+0.6f*s.f+0.15f)*exp(-min(age,25.f)/9);
    }
    pair<int,int> segment(int u,int group) const {
        auto lo=lower_bound(ev.begin(),ev.end(),make_pair(u,group),[&](const Event&a,const pair<int,int>&b){
            return make_pair(a.u,items[a.i].group)<b;});
        auto hi=upper_bound(lo,ev.end(),make_pair(u,group),[&](const pair<int,int>&a,const Event&b){
            return a<make_pair(b.u,items[b.i].group);});
        return {lo-ev.begin(),hi-ev.begin()};
    }
    const vector<Neighbor>& neighbors(int seed) {
        int shard=seed%64;
        auto &cache=caches[shard];
        {lock_guard<mutex> lock(cache_locks[shard]);
        auto it=cache.find(seed); if(it!=cache.end())return it->second;}
        unordered_map<int,pair<float,float>> counts;
        int l=offsets[seed], r=offsets[seed+1];
        // Ограничиваем число очень популярных объявлений, чтобы не раздувать время.
        int step=max(1,(r-l+159)/160);
        unordered_set<int> users;
        for(int p=l;p<r;p+=step){
            int pos=inverted[p]; auto &a=ev[pos];
            if(!users.insert(a.u).second)continue;
            int gr=items[seed].group;
            unordered_map<int,pair<float,float>> local;
            for(int j=max(0,pos-65);j<min((int)ev.size(),pos+66);j++){
                auto &b=ev[j];
                if(b.u!=a.u || items[b.i].group!=gr || b.i==seed || b.t>=cut)continue;
                int delta=abs(b.t-a.t);
                if(delta>3*DAY)continue;
                float w=exp(-delta/float(8*3600))*0.8f+0.2f*exp(-delta/float(DAY));
                w*=exp(-max(0,cut-b.t)/float(14*DAY));
                auto &x=local[b.i];
                x.first=max(x.first,w*(b.e==2?2.3f:b.e==1?1.5f:1.f));
                if(b.e==2)x.second=max(x.second,w);
            }
            float norm=1/sqrt(1+local.size()/12.f);
            for(auto &kv:local){
                auto &x=counts[kv.first];x.first+=kv.second.first*norm; x.second+=kv.second.second*norm;
            }
        }
        vector<Neighbor> out;out.reserve(counts.size());
        for(auto &kv:counts){
            int i=kv.first;
            float norm=pow(1.f+stats[i].v,0.27f);
            out.push_back({i,kv.second.first/norm,kv.second.second/norm});
        }
        auto cmp=[](const Neighbor&a,const Neighbor&b){float x=a.score+1.5f*a.contact,y=b.score+1.5f*b.contact;return x!=y?x>y:a.i<b.i;};
        if(out.size()>65){nth_element(out.begin(),out.begin()+65,out.end(),cmp);out.resize(65);}
        sort(out.begin(),out.end(),cmp);
        lock_guard<mutex> lock(cache_locks[shard]);
        return cache.emplace(seed,move(out)).first->second;
    }
public:
    Generator(const vector<Item>&it,const vector<Event>&e,int c):items(it),ev(e),cut(c),stats(it.size()),offsets(it.size()+1){
        int maxgroup=0;
        for(auto &i:items)maxgroup=max(maxgroup,i.group);
        vector<Top> gt(maxgroup+1);
        unordered_map<uint64_t,Top> lt;
        for(auto &x:ev) if(x.t<cut){
            auto &s=stats[x.i];s.last=max(s.last,x.t);
            if(x.e==0){s.v++;if(x.t>=cut-DAY)s.v1++;if(x.t>=cut-6*3600)s.v6++;}
            if(x.e==1){s.f++;if(x.t>=cut-7*DAY)s.f7++;}
            if(x.e==2){s.m++;if(x.t>=cut-7*DAY)s.m7++;if(x.t>=cut-DAY)s.m1++;}
            offsets[x.i+1]++;
        }
        for(size_t i=1;i<offsets.size();i++)offsets[i]+=offsets[i-1];
        inverted.resize(offsets.back());
        vector<int> fill=offsets;
        for(int j=0;j<(int)ev.size();j++)if(ev[j].t<cut)inverted[fill[ev[j].i]++]=j;
        for(int i=0;i<(int)items.size();i++){
            auto &a=items[i];float s=popularity(i);
            keep(gt[a.group],s,i,180);
            if(stats[i].v || stats[i].m || stats[i].f)keep(lt[loc_key(a.group,a.loc)],s,i,80);
        }
        group_top.resize(gt.size());
        for(size_t i=0;i<gt.size();i++)group_top[i]=unpack(gt[i]);
        for(auto &kv:lt)loc_top[kv.first]=unpack(kv.second);
        cerr<<"Index built at "<<cut<<", events "<<inverted.size()<<endl;
    }
    void query(const Query &q, const unordered_set<int>& pos, ofstream &out, ofstream &meta, int qi){
        int g=items[q.i].group, loc=items[q.i].loc;
        auto [l,r]=segment(q.u,g);
        unordered_map<int,Cand> cs;
        unordered_set<int> blocked;
        unordered_map<int,int> seen_locs;
        vector<pair<int,int>> seeds;
        int nviews=0, nmessages=0;
        for(int j=l;j<r && ev[j].t<cut;j++){
            auto &e=ev[j];
            if(e.e==2){blocked.insert(e.i);nmessages++;continue;}
            if(e.e==0){nviews++;seen_locs[items[e.i].loc]++;}
            auto &x=cs[e.i];x.last=max(x.last,e.t);
            if(x.first==-3000000)x.first=e.t;
            if(e.e==0){x.v++;x.last_v=e.t;if(e.t>=cut-DAY)x.v1++;if(e.t>=cut-6*3600)x.v6++;}else {x.f++;x.last_f=e.t;if(e.t>=cut-DAY)x.f1++;}
        }
        for(int j=r-1;j>=l && seeds.size()<9;j--){
            auto &e=ev[j];
            if(e.t>=cut || e.i==q.i || cut-e.t>4*DAY)continue;
            bool exists=false;for(auto &s:seeds)if(s.first==e.i)exists=true;
            if(!exists)seeds.emplace_back(e.i,e.t);
        }
        for(auto &n:neighbors(q.i)){auto &x=cs[n.i];x.a=n.score;x.ac=n.contact;}
        for(auto &s:seeds){
            float w=exp(-max(0,cut-s.second)/float(DAY));
            for(auto &n:neighbors(s.first)){auto &x=cs[n.i];x.p+=n.score*w;x.pc+=n.contact*w;}
        }
        auto &gt=group_top[g];
        for(int j=0;j<min(100,(int)gt.size());j++)cs.try_emplace(gt[j]);
        auto li=loc_top.find(loc_key(g,loc));
        if(li!=loc_top.end())for(int i:li->second)cs.try_emplace(i);
        // Локация, в которой пользователь чаще всего смотрел объявления.
        int bestloc=loc,bc=0;for(auto &kv:seen_locs)if(kv.second>bc || (kv.second==bc && kv.first<bestloc)){bestloc=kv.first;bc=kv.second;}
        if(bestloc!=loc){auto it=loc_top.find(loc_key(g,bestloc));if(it!=loc_top.end())for(int i:it->second)cs.try_emplace(i);}
        vector<pair<float,int>> candidates;
        for(auto &kv:cs){
            int i=kv.first;auto &x=kv.second;
            if(i==q.i || blocked.count(i))continue;
            float recent=(x.v||x.f)? exp(-max(0,cut-x.last)/float(2*DAY)):0.f;
            float score=6*recent+2.0f*logn(x.f)+0.75f*logn(x.v)+
              3.2f*logn(x.a+2*x.ac)+3.6f*logn(x.p+2*x.pc)+
              .30f*logn(popularity(i))+.45f*(items[i].loc==loc);
            candidates.emplace_back(score,i);
        }
        auto cmp=[](auto&a,auto&b){return a.first!=b.first?a.first>b.first:a.second<b.second;};
        if(candidates.size()>100){nth_element(candidates.begin(),candidates.begin()+100,candidates.end(),cmp);candidates.resize(100);}
        sort(candidates.begin(),candidates.end(),cmp);
        int n=candidates.size(), target=pos.size();
        meta.write((char*)&qi,4);meta.write((char*)&n,4);meta.write((char*)&target,4);
        for(auto &entry:candidates){
            int i=entry.second;const auto &x=cs[i];const auto &s=stats[i];
            int label=pos.count(i);
            int raw=items[i].id;
            float arr[NF]={
                entry.first,logn(x.a),logn(x.ac),logn(x.p),logn(x.pc),
                logn(x.v),logn(x.f),float(x.v>0||x.f>0),logn((cut-x.last)/3600.f),
                logn((cut-x.first)/3600.f),logn(s.v),logn(s.f),logn(s.m),
                logn(s.v1),logn(s.m7),logn((cut-s.last)/3600.f),
                float(items[i].loc==loc),float(items[i].loc==bestloc),
                logn(seen_locs[items[i].loc]),float((s.m+0.4)/(s.v+20.)),
                float((s.m7+0.2)/(s.v+10.)),logn(nviews),logn(nmessages),
                logn((cut-q.t)/3600.f),float(g),
                logn(x.v1),logn(x.v6),logn(x.f1),
                logn((cut-x.last_v)/3600.f),logn((cut-x.last_f)/3600.f),
                logn(s.m1),logn(s.v6),logn(s.f7),
                float((s.m1+.2)/(s.v1+8.)),
                float((x.a+0.001)/(x.p+0.01)),
                float((s.f+1.)/(s.v+20.))
            };
            out.write((char*)&raw,4);out.write((char*)&label,4);out.write((char*)arr,sizeof(arr));
        }
    }
    void validation(string prefix) {
        ofstream out(prefix+".bin",ios::binary), meta(prefix+".meta",ios::binary);
        int qi=0;
        for(int l=0,r;l<(int)ev.size();l=r){
            int u=ev[l].u,g=items[ev[l].i].group;
            r=l+1;while(r<(int)ev.size() && ev[r].u==u && items[ev[r].i].group==g)r++;
            if(ev[l].t>=cut || ev[r-1].t<cut)continue;
            unordered_set<int> positive,blocked;
            vector<Query> queries;
            for(int j=l;j<r;j++){
                auto &e=ev[j];
                if(e.t<cut){
                    if(e.e==2)blocked.insert(e.i);
                    if(e.e==0 && e.t>=cut-6*3600)queries.push_back({u,e.i,e.t});
                }else if(e.t<cut+DAY && e.e==2)positive.insert(e.i);
            }
            if(positive.empty()||queries.empty())continue;
            for(int i:blocked)positive.erase(i);
            if(positive.empty())continue;
            unordered_set<int> done;
            for(int j=(int)queries.size()-1;j>=0;j--){
                auto &q=queries[j];if(!done.insert(q.i).second)continue;
                auto p=positive;p.erase(q.i);if(p.empty())continue;
                query(q,p,out,meta,qi++);
            }
        }
        cerr<<"Validation queries: "<<qi<<endl;
    }
    void test(const vector<Query>& qs,string prefix) {
        const int threads=6;
        vector<thread> workers;
        for(int k=0;k<threads;k++)workers.emplace_back([&,k]{
            string part=prefix+"."+to_string(k);
            ofstream out(part+".bin",ios::binary), meta(part+".meta",ios::binary);
            unordered_set<int> empty;
            int l=qs.size()*k/threads,r=qs.size()*(k+1)/threads;
            for(int j=l;j<r;j++){
                query(qs[j],empty,out,meta,j);
                if((j-l)%15000==0)cerr<<"test part "<<k<<": "<<j-l<<" / "<<r-l<<endl;
            }
        });
        for(auto &t:workers)t.join();
    }
};
int main(int argc,char**argv){
    if(argc!=3){cerr<<"Usage: candidates WORK train|valid|test\n";return 1;}
    string w=argv[1],mode=argv[2];
    auto items=readbin<Item>(w+"/items.bin");
    auto events=readbin<Event>(w+"/events.bin");
    cerr<<items.size()<<" items, "<<events.size()<<" events\n";
    int cut=mode=="train"?-2*DAY:mode=="train3"?-3*DAY:mode=="train4"?-4*DAY:mode=="valid"?-DAY:0;
    Generator gen(items,events,cut);
    if(mode=="test"){
        auto req=readbin<Query>(w+"/requests.bin");gen.test(req,w+"/"+mode);
    }else gen.validation(w+"/"+mode);
}
