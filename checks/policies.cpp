#define CROPS_AS_HEADER
#include "crops.cpp"
#include <map>
struct Rule{
    std::string name;
    int prefix=0,anchor=0,until=0,pct=0,fav=0;
    bool robust=false;
};
static Box anchor(const Doc& d,int type,bool text){
    const Page& p=*d.p;
    if(text){
        vector<int> edges;
        for(int j=0;j<=p.w;++j)if(d.starts[j])edges.push_back(j);
        int first=edges.size()>=3?1:0;
        int span=type==2&&int(edges.size())>first+2?2:1;
        Box ans{};I best=std::numeric_limits<I>::min();
        for(int j=first;j+span<(int)edges.size();j++){
            Box b{0,0,edges[j],edges[j+span]-1};
            I s=type==3?I(-j):type==4?I(b.area()):d.check(b);
            if(s>best){best=s;ans=b;}
        }
        return ans;
    }
    int f=type==2?4:2;
    int h=(p.h+f-1)/f,w=(p.w+f-1)/f;
    int t=(p.h-h)/2,l=(p.w-w)/2;
    Box ans{t,t+h-1,l,l+w-1};
    if(type==3)return ans;
    I best=std::numeric_limits<I>::min();
    for(int y=0;y+h<=p.h;++y)for(int x=0;x+w<=p.w;++x){
        Box b{y,y+h-1,x,x+w-1};I s=d.check(b);
        if(s>best){best=s;ans=b;}
    }
    return ans;
}
static void evaluate(const vector<Doc>& d,const vector<std::array<Box,5>>& hints,
                     const vector<int>& grade,Rule rule,bool sent){
    const int N=d.size(),step=rule.fav?N+1:1;
    vector<vector<State>> fronts(N+1);
    fronts[N]={{d.back().target,0,-1,-1}};
    int ceiling=0;
    for(int i=N-1;i>=0;--i){
        auto& a=d[i];auto& p=*a.p;
        auto& older=fronts[i+1];
        auto& fresh=fronts[i];
        ceiling+=p.h*p.w*step+(step>1);
        vector<State> best(ceiling+1);
        Key need=i==N-1?a.target:Key{d[i+1].p->baseline*128,-d[i+1].p->doc};
        I baseline=p.baseline*128;
        I minscore=a.target.first+I((__int128_t(baseline-a.target.first)*rule.pct+99)/100);
        for(int j=0;j<(int)a.candidates.size();++j){
            const Option& o=a.candidates[j];
            if(i<rule.prefix && o.r.area()!=p.h*p.w)continue;
            if(i>=rule.prefix && i<rule.until&&!o.r.contains(hints[i][rule.anchor]))continue;
            if(sent&&!o.aligned)continue;
            const Key k{o.score,-p.doc};
            if(o.score<minscore || (rule.robust&&k<=need))continue;
            int l=0,r=older.size();
            while(l<r){
                int mid=(l+r)/2;
                if(older[mid].edge<k)r=mid;else l=mid+1;
            }
            if(l==(int)older.size())continue;
            int cost=older[l].cost+step*o.r.area()+(rule.fav&&grade[i]>=rule.fav&&!o.hit);
            auto& x=best[cost];
            if(x.cost==-1||k<x.edge||(k==x.edge&&o.r.key()<a.candidates[x.index].r.key()))
                x=State{k,cost,j,l};
        }
        for(auto& x:best)if(x.cost!=-1&&(fresh.empty()||x.edge<fresh.back().edge))fresh.push_back(x);
        must(!fresh.empty());
    }
    int parent=0,tot=0;
    Key prev{std::numeric_limits<I>::max(),0};
    for(int i=0;i<N;++i){
        const auto& st=fronts[i][parent];
        const auto& a=d[i];const auto& o=a.candidates[st.index];const auto& p=*a.p;
        auto [t,b,l,r]=o.r;
        I verify=a.check(o.r);
        must(verify==o.score&&prev>st.edge&&st.edge>a.target);
        if(rule.robust&&i+1<N)must(st.edge>Key{d[i+1].p->baseline*128,-d[i+1].p->doc});
        if(i<rule.prefix)must(o.r.area()==p.h*p.w);
        if(i>=rule.prefix&&i<rule.until)must(o.r.contains(hints[i][rule.anchor]));
        must((!sent||o.aligned)&&(__int128_t(o.score-a.target.first)*100>=__int128_t(rule.pct)*(p.baseline*128-a.target.first)));
        prev=st.edge;parent=st.parent;tot+=o.r.area();
        std::cout<<p.q<<','<<p.doc<<','<<p.rank<<','<<rule.name<<','<<sent<<','<<p.h*p.w<<','<<o.r.area()<<','
            <<grade[i]<<','<<int(o.hit)<<','<<t<<','<<b<<','<<l<<','<<r<<'\n';
    }
    must(parent==0&&tot==fronts[0][0].cost/step);
}
int main(int argc,char** argv){
    must(argc==4||argc==5);
    const bool text=std::string(argv[3])=="text";
    const auto pages=loadpages(argv[1],300);
    std::ifstream f(argv[2]);
    vector<vector<Doc>> ds(pages.size()/10,vector<Doc>(10));
    std::map<std::pair<int,int>,int> level;
    if(argc==5){std::ifstream lab(argv[4]);int q,d,g;while(lab>>q>>d>>g)level[{q,d}]=g;}
    for(auto& p:pages){
        int q,d,k,alt,n;I score;f>>q>>d>>k>>alt>>score>>n;
        must(f.good()&&p.q==q&&p.doc==d&&p.rank==k&&alt!=d);
        auto& job=ds.at(q).at(k);
        job.target={score*128,-alt};job.p=&p;
        if(n){
            job.starts.resize(p.w+1);
            for(int i=0;i<n;i++){int a;f>>a;job.starts.at(a)=true;}
        }
        int rel;f>>rel;
        for(int i=0;i<rel;i++){
            Box x{0,0,0,0};if(!text)f>>x.t>>x.b;f>>x.l>>x.r;
            must(x.l>=0&&x.t>=0&&x.r>=x.l&&x.b>=x.t&&x.r<p.w&&x.b<p.h);
            job.gold.push_back(x);
        }
        if(text)level[{q,d}]=rel>0;
        must((rel>0)==(level[{q,d}]>0));
    }
    vector<Rule> rules{{"order"},{"full1",1},{"full2",2},{"full3",3},{"full5",5},
      {"keep80",0,0,0,80},{"keep90",0,0,0,90},{"keep95",0,0,0,95},{"keep99",0,0,0,99},{"exact",0,0,0,100},
      {"expand",0,0,0,0,0,true},{"anchor3",0,1,3},{"anchor10",0,1,10},{"anchor2x3",0,2,3},
      {"anchor2x10",0,2,10},{"head_anchor",1,1,5},{"control3",0,3,3},{"control10",0,3,10},
      {"ties",0,0,0,0,1}};
    if(text){rules.push_back({"long3",0,4,3});rules.push_back({"long10",0,4,10});}
    else rules.push_back({"ties2",0,0,0,0,2});
#ifdef FAIR_CONTROLS
    rules={{"head_first",1,3,5},{"full4",4},{"full6",6},{"full7",7},{"full8",8},{"full9",9},{"full10",10}};
    if(text)rules.push_back({"head_long",1,4,5});
#endif
    std::cout<<"q,doc,rank,policy,sent,n,size,grade,hit,t,b,l,r\n";
    for(int q=0;q<(int)ds.size();++q){
        vector<std::array<Box,5>> hints(10);vector<int> grade;
        for(int i=0;i<10;++i){
            auto& d=ds[q][i];
            d.generate();
            grade.push_back(level[{q,d.p->doc}]);
            for(int j=1;j<=(text?4:3);j++)hints[i][j]=anchor(d,j,text);
        }
        for(auto rule:rules)for(int s=0;s<=(text?1:0);s++)evaluate(ds[q],hints,grade,rule,bool(s));
        vector<Doc>().swap(ds[q]);
        if((q+1)%50==0)std::cerr<<q+1<<" OK\n";
    }
    std::cerr<<"verified "<<ds.size()<<" queries\n";
}
