#include "masks.hpp"
#include <functional>
#include <cstring>
using Key=std::pair<I,int>;
constexpr I detail=I(1)<<55;
constexpr int NO=100000000;
static I enc(float x){
    double z=double(x)*detail;
    if(std::abs(z)>2*detail||I(z)!=z)throw std::runtime_error("crop fixed precision");
    return I(z);
}
static void must(bool x){if(!x)throw std::runtime_error("contract");}
struct Option{
    I score;
    Box r;
    bool aligned=false,hit=false;
};
struct Doc{
    const Page* p=nullptr;
    Key target;
    vector<bool> starts;
    vector<Box> gold;
    vector<Option> candidates;
    bool contains(Box x)const{
        for(auto b:gold)if(x.contains(b))return true;
        return false;
    }
    bool allow(const Option& x,bool sentence,bool evidence)const{
        return (!sentence||x.aligned)&&(!evidence||gold.empty()||x.hit);
    }
    I check(Box b)const{
        I s=0;
        for(int i=0;i<p->m;i++){
            float top=p->permanent[i];
            for(int y=b.t;y<=b.b;y++)for(int x=b.l;x<=b.r;x++)
                top=max(top,p->grid[(i*p->h+y)*p->w+x]);
            s+=enc(top);
        }
        return s;
    }
    void generate(){
        int m=p->m,H=p->h,W=p->w;
        must(1<=m&&m<=128);
        I floor[128];
        vector<I> a(H*W*m),band(m*W);
        for(int i=0;i<m;i++){
            floor[i]=enc(p->permanent[i]);
            for(int j=0;j<H*W;j++)a[j*m+i]=enc(max(p->permanent[i],p->grid[i*H*W+j]));
        }
        const I threshold=target.first+(p->doc>-target.second);
        for(int t=0;t<H;t++){
            for(int x=0;x<W;x++)std::copy(floor,floor+m,&band[x*m]);
            for(int b=t;b<H;b++){
                for(int j=0;j<m*W;j++)band[j]=max(band[j],a[b*m*W+j]);
                for(int l=0;l<W;l++){
                    I peak[128];std::copy(floor,floor+m,peak);
                    for(int r=l;r<W;r++){
                        I s=0;
                        for(int i=0;i<m;i++){peak[i]=max(peak[i],band[r*m+i]);s+=peak[i];}
                        if(s>=threshold)candidates.push_back({s,{t,b,l,r},starts.empty()||(starts[l]&&starts[r+1]),contains({t,b,l,r})});
                    }
                }
            }
        }
        must(!candidates.empty());
        must(check({0,H-1,0,W-1})==p->baseline*128);
        must(Key{p->baseline*128,-p->doc}>target);
    }
};
struct State{Key edge;int cost=-1,index=-1,parent=-1;};
struct Answer{int cost=0;vector<int> items;};
// Reverse scan saves the easiest (lowest) first score of every suffix at a
// given cost. An independently reversed comparison tests the optimum by prefixes.
static Answer dp(const vector<Doc>& docs,bool sent,bool gold,bool back){
    const int n=docs.size();
    vector<vector<State>> levels(n+1);
    levels[0].push_back({back?docs[0].target:Key{std::numeric_limits<I>::max(),0},0,-1,-1});
    int total=0;
    for(int step=1;step<=n;step++){
        const auto& d=docs[back?n-step:step-1];
        total+=d.p->h*d.p->w;
        auto& prev=levels[step-1];auto& curr=levels[step];
        vector<State> best(total+1);
        for(int j=0;j<(int)d.candidates.size();j++){
            auto& c=d.candidates[j];
            if(!d.allow(c,sent,gold))continue;
            const Key key{c.score,-d.p->doc};
            // Frontiers ordered by increasing cost, first compatible state suffices.
            int a=0,b=prev.size();
            while(a<b){
                int k=(a+b)/2;
                if(back?prev[k].edge<key:prev[k].edge>key)b=k;
                else a=k+1;
            }
            if(a==(int)prev.size())continue;
            int z=c.r.area()+prev[a].cost;
            auto& opt=best[z];
            if(opt.cost<0||(back?key<opt.edge:key>opt.edge)||
               (key==opt.edge&&c.r.key()<d.candidates[opt.index].r.key()))
                opt={key,z,j,a};
        }
        for(auto& s:best)if(s.cost>=0 && (curr.empty()||(back?s.edge<curr.back().edge:s.edge>curr.back().edge)))curr.push_back(s);
        must(!curr.empty());
    }
    Answer out;
    out.cost=levels[n][0].cost;
    out.items.resize(n);
    int prev=0;
    for(int step=n;step>0;--step){
        const auto& v=levels[step][prev];out.items[back?n-step:step-1]=v.index;prev=v.parent;
    }
    int c=0;
    Key key=docs[0].target;
    for(int j=n-1;j>=0;--j){
        const Doc& d=docs[j];const auto& s=d.candidates[out.items[j]];
        must(key<Key{s.score,-d.p->doc}&&d.check(s.r)==s.score&&d.allow(s,sent,gold));
        key={s.score,-d.p->doc};c+=s.r.area();
    }
    must(c==out.cost);
    return out;
}
static int brute(const vector<Doc>& ds,int j,Key end){
    if(j<0)return 0;
    int opt=NO;
    for(const auto& x:ds[j].candidates)if(Key{x.score,-ds[j].p->doc}>end)
        opt=min(opt,x.r.area()+brute(ds,j-1,{x.score,-ds[j].p->doc}));
    return opt;
}
static void synthetic(){
    std::mt19937 rng(70178);
    for(int i=0;i<500;i++){
        vector<Page> ps(4);
        for(int j=0;j<4;j++){
            Page& p=ps[j];p.doc=j;p.m=2;p.h=2;p.w=2;
            for(int k=0;k<2;k++){
                p.permanent.push_back(-1.f);
                float b=-1;
                for(int v=0;v<4;v++){float x=float(int(rng()%9)-4)/4;p.grid.push_back(x);b=max(b,x);}
                p.baseline+=fixed(b);
            }
        }
        std::sort(ps.begin(),ps.end(),[](const Page&x,const Page&y){return Key{x.baseline,-x.doc}>Key{y.baseline,-y.doc};});
        vector<Doc> ds(3);
        for(int j=0;j<3;j++){
            ds[j].p=&ps[j];ds[j].target={ps[3].baseline*128,-ps[3].doc};
            ds[j].generate();
            for(auto& c:ds[j].candidates)must(ds[j].check(c.r)==c.score);
        }
        int opt=brute(ds,2,ds[0].target);
        must(dp(ds,false,false,true).cost==opt&&dp(ds,false,false,false).cost==opt);
    }
}
static void emit_box(const Option& a){
    std::cout<<','<<a.r.area()<<','<<a.r.t<<','<<a.r.b<<','<<a.r.l<<','<<a.r.r<<','<<a.hit;
}
static void one(const vector<Doc>& docs,bool sent,bool text){
    Answer rank=dp(docs,sent,false,true);
    must(rank.cost==dp(docs,sent,false,false).cost);
    Answer oracle=rank;
    bool any=std::any_of(docs.begin(),docs.end(),[](auto&d){return !d.gold.empty();});
    if(any){oracle=dp(docs,sent,true,true);must(oracle.cost==dp(docs,sent,true,false).cost);}
    int totSet=0,totFull=0;
    for(size_t j=0;j<docs.size();j++){
        auto& d=docs[j];
        int a=-1,b=-1,setgold=NO,fullgold=NO;
        for(int i=0;i<(int)d.candidates.size();i++){
            const auto& t=d.candidates[i];
            if(!d.allow(t,sent,false))continue;
            auto preferred=[&](int prior){
                if(prior<0)return true;
                auto& z=d.candidates[prior];
                if(z.r.area()!=t.r.area())return t.r.area()<z.r.area();
                if(z.score!=t.score)return t.score>z.score;
                return t.r.key()<z.r.key();
            };
            if(preferred(a))a=i;
            if(t.hit)setgold=min(setgold,t.r.area());
            if(t.score==d.p->baseline*128){
                if(preferred(b))b=i;
                if(t.hit)fullgold=min(fullgold,t.r.area());
            }
        }
        must(a>=0&&b>=0);
        const auto& sa=d.candidates[a];const auto& sb=d.candidates[b];
        must(d.check(sa.r)==sa.score&&d.check(sb.r)==sb.score);
        if(!d.gold.empty())must(setgold<NO&&fullgold<NO);
        totSet+=sa.r.area();totFull+=sb.r.area();
        const Page& p=*d.p;
        std::cout<<p.q<<','<<p.doc<<','<<p.rank<<','<<p.h<<','<<p.w<<','<<sent<<','<<!d.gold.empty();
        emit_box(sa);emit_box(d.candidates[rank.items[j]]);emit_box(sb);
        std::cout<<','<<(setgold==NO?0:setgold)<<','<<(fullgold==NO?0:fullgold)<<','<<d.candidates[oracle.items[j]].r.area()<<'\n';
    }
    must(totSet<=rank.cost&&rank.cost<=totFull&&rank.cost<=oracle.cost);
    (void)text;
}
#ifndef CROPS_AS_HEADER
int main(int argc,char** argv){
    synthetic();
    if(argc==1){std::cout<<"500 controls OK\n";return 0;}
    must(argc==4);
    auto pages=loadpages(argv[1],300);
    std::ifstream f(argv[2]);
    bool text=std::string(argv[3])=="text";
    vector<vector<Doc>> tasks(pages.size()/10,vector<Doc>(10));
    for(auto& p:pages){
        int q,d,k,alt,n;I score;f>>q>>d>>k>>alt>>score>>n;
        must(f.good()&&p.q==q&&p.doc==d&&p.rank==k&&alt!=d);
        auto& job=tasks.at(q).at(k);
        job.target={score*128,-alt};job.p=&p;
        if(n){
            job.starts.resize(p.w+1);
            for(int i=0;i<n;i++){int a;f>>a;job.starts.at(a)=true;}
        }
        int rel;f>>rel;
        for(int i=0;i<rel;i++){
            Box x{0,0,0,0};
            if(!text)f>>x.t>>x.b;
            f>>x.l>>x.r;
            must(x.l>=0&&x.t>=0&&x.r>=x.l&&x.b>=x.t&&x.r<p.w&&x.b<p.h);
            job.gold.push_back(x);
        }
        must(f.good());
    }
    std::cout<<"q,doc,rank,h,w,sent,gold";
    for(auto s:{"set","order","same"})for(auto attr:{"size","t","b","l","r","hit"})std::cout<<','<<s<<'_'<<attr;
    std::cout<<",gold_set_min,gold_same_min,gold_order_size\n";
    int j=0;
    for(auto& ds:tasks){
        for(auto& d:ds)d.generate();
        one(ds,false,text);
        if(text)one(ds,true,text);
        vector<Doc>().swap(ds);
        if(++j%50==0)std::cerr<<"validated "<<j<<'\n';
    }
    std::cerr<<"finished "<<j<<" queries\n";
}

#endif
