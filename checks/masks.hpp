#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
using std::vector;
using std::max;
using std::min;
using I=std::int64_t;
using U=std::uint32_t;
constexpr I scale=I(1)<<48;
inline I fixed(float v) {
    const double z=double(v)*double(scale);
    if(!(std::abs(z)<double(2*scale))||double(I(z))!=z) throw std::runtime_error("not exact");
    return I(z);
}
struct Page {
    int q{},doc{},rank{},m{},h{},w{};
    I baseline{},threshold{},runner{};
    vector<float> permanent,grid;
};
template<typename T> void readN(std::ifstream& f,T *x,std::size_t n) {
    f.read(reinterpret_cast<char*>(x),n*sizeof(T));
    if(!f)throw std::runtime_error("bad input length");
}
inline vector<Page> loadpages(const char* path,unsigned maxSide=128) {
    std::ifstream f(path,std::ios::binary);
    char tag[8]; readN(f,tag,8);
    U n[2]; readN(f,n,2);
    if(std::string(tag,tag+8)!="MATRIX01"||n[0]>10000||n[1]!=48)throw std::runtime_error("unexpected format");
    vector<Page> ret(n[0]);
    for(auto& p:ret){
        U t[6];I v[3]; readN(f,t,6); readN(f,v,3);
        for(int j=3;j<=5;++j)if(t[j]<1||t[j]>(j==3?128:maxSide))throw std::runtime_error("size");
        p.q=t[0];p.doc=t[1];p.rank=t[2];p.m=t[3];p.h=t[4];p.w=t[5];
        p.baseline=v[0];p.threshold=v[1];p.runner=v[2];
        p.permanent.resize(p.m);p.grid.resize(p.m*p.h*p.w);
        readN(f,p.permanent.data(),p.m);readN(f,p.grid.data(),p.grid.size());
    }
    if(f.peek()!=std::ifstream::traits_type::eof())throw std::runtime_error("trailing bytes");
    return ret;
}
struct Box {
    int t{},b{},l{},r{};
    int area() const{return (b+1-t)*(r+1-l);}
    bool contains(const Box& e)const{return t<=e.t && b>=e.b && l<=e.l && r>=e.r;}
    auto key()const{return std::tie(t,b,l,r);}
};
struct Gap {Box box; I delta;};
struct Sol {
    int area=0;
    Box rect{0,-1,0,-1};
    void see(Box x) {
        if(!area || x.area()<area){area=x.area();rect=x;}
    }
};
// Four profiles of outside maxima, stored contiguously by token at each boundary.
struct Profiles {
    int h,w,m;
    vector<I> n,s,e,a;
    vector<I> hi,lo;
    vector<int> px,py;
    I base=0,permanent=0;
    explicit Profiles(const Page& p):h(p.h),w(p.w),m(p.m),n(h*m),s(h*m),e(w*m),a(w*m),hi(m),lo(m),px(m),py(m){
        vector<float> row(h),col(w);
        for(int i=0;i<m;++i){
            const float z=p.permanent[i];
            const float *g=p.grid.data()+i*h*w;
            std::fill(col.begin(),col.end(),z);
            for(int y=0;y<h;++y){
                float best=z;
                for(int x=0;x<w;++x){float v=g[y*w+x];best=max(best,v);col[x]=max(col[x],v);}
                row[y]=best;
            }
            lo[i]=fixed(z);
            I work=lo[i];
            for(int y=0;y<h;++y){
                n[y*m+i]=work;
                I v=fixed(row[y]);
                if(v>work)py[i]=y;
                work=max(work,v);
            }
            hi[i]=work;
            work=lo[i];
            for(int y=h-1;y>=0;--y){s[y*m+i]=work;work=max(work,fixed(row[y]));}
            work=lo[i];
            for(int x=0;x<w;++x){
                a[x*m+i]=work;
                I v=fixed(col[x]);
                if(v>work)px[i]=x;
                work=max(work,v);
            }
            if(hi[i]!=work)throw std::runtime_error("profile mismatch");
            work=lo[i];
            for(int x=w-1;x>=0;--x){e[x*m+i]=work;work=max(work,fixed(col[x]));}
            base+=hi[i];permanent+=lo[i];
        }
        if(p.baseline!=base)throw std::runtime_error("baseline mismatch");
    }
    I score(Box b)const{
        const I *N=&n[b.t*m],*S=&s[b.b*m],*A=&a[b.l*m],*E=&e[b.r*m];
        I z=0;
        for(int i=0;i<m;i++) z+=max(max(N[i],S[i]),max(A[i],E[i]));
        return z;
    }
    vector<Gap> events(int maxH,int maxW)const{
        vector<Gap> out;out.reserve(4*m);
        for(int i=0;i<m;++i){
            if(hi[i]==lo[i])continue;
            int t=py[i],b=py[i],l=px[i],r=px[i];
            I v=hi[i];
            // A boundary moves monotonically until every tie at this level is inside.
            while(v>lo[i]){
                while(n[t*m+i]==v)--t;
                while(s[b*m+i]==v)++b;
                while(a[l*m+i]==v)--l;
                while(e[r*m+i]==v)++r;
                if(b+1-t>maxH||r+1-l>maxW)break;
                const I next=max(max(n[t*m+i],s[b*m+i]),max(a[l*m+i],e[r*m+i]));
                if(!(v>next&&next>=lo[i]))throw std::runtime_error("bad gap");
                out.push_back({{t,b,l,r},v-next});
                v=next;
            }
        }
        return out;
    }
};
inline void mergeGaps(vector<Gap>& g){
    std::sort(g.begin(),g.end(),[](const Gap&x,const Gap&y){return x.box.key()<y.box.key();});
    int cnt=0;
    for(auto e:g){
        if(cnt>0&&g[cnt-1].box.key()==e.box.key())g[cnt-1].delta+=e.delta;
        else g[cnt++]=e;
    }
    g.resize(cnt);
}
inline I exactLoss(const vector<Gap>& g,Box b){
    I res=0;
    for(auto& e:g)if(b.contains(e.box))res+=e.delta;
    return res;
}
inline I actual(const Page& p,Box b){
    // Deliberately raw, with no axis reductions or gap tables.
    I sum=0;
    for(int i=0;i<p.m;i++){
        float v=p.permanent[i];
        for(int y=0;y<p.h;++y)for(int x=0;x<p.w;++x){
            if(y<b.t||y>b.b||x<b.l||x>b.r)v=max(v,p.grid[(i*p.h+y)*p.w+x]);
        }
        sum+=fixed(v);
    }
    return sum;
}
inline vector<I> slidesFour(const Profiles& z,int h,int w){
    int R=z.h-h+1,C=z.w-w+1;
    vector<I> ans(R*C);
    for(int t=0;t<R;t++)for(int l=0;l<C;l++)ans[t*C+l]=z.base-z.score({t,t+h-1,l,l+w-1});
    return ans;
}
inline vector<I> slidesGaps(int H,int W,const vector<Gap>& g,int h,int w){
    int R=H-h+1,C=W-w+1;
    vector<I> diff(R*C,0);
    for(const Gap& e:g){
        auto [t,b,l,r]=e.box;
        int i0=max(0,b+1-h),i1=min(t+1,R),j0=max(0,r+1-w),j1=min(l+1,C);
        if(i0>=i1 || j0>=j1)continue;
        diff[i0*C+j0]+=e.delta;
        if(i1<R)diff[i1*C+j0]-=e.delta;
        if(j1<C)diff[i0*C+j1]-=e.delta;
        if(i1<R&&j1<C)diff[i1*C+j1]+=e.delta;
    }
    for(int y=0;y<R;++y){
        I v=0;
        for(int x=0;x<C;++x){
            int i=y*C+x;v+=diff[i];diff[i]=v+(y?diff[i-C]:0);
        }
    }
    return diff;
}
// Strong comparator: monotonic sweep over column endpoints for every row span.
inline Sol minFour(const Profiles& z,I goal) {
    Sol ret;
    if(z.base-z.permanent<goal)return ret;
    const bool tr=z.h>z.w;
    const int H=min(z.h,z.w),W=max(z.h,z.w),m=z.m;
    const auto& u=tr?z.a:z.n; const auto& v=tr?z.e:z.s;
    const auto& p=tr?z.n:z.a; const auto& q=tr?z.s:z.e;
    vector<I> band(m);
    for(int t=0;t<H;++t)for(int b=t;b<H;++b){
        if(ret.area&&b+1-t>=ret.area)break;
        I least=0;
        for(int i=0;i<m;++i){band[i]=max(u[t*m+i],v[b*m+i]);least+=band[i];}
        if(z.base-least<goal)continue;
        int l=0;
        for(int r=0;r<W;++r){
            while(l<=r){
                I s=0;
                for(int i=0;i<m;++i)s+=max(band[i],max(p[l*m+i],q[r*m+i]));
                if(z.base-s<goal)break;
                ret.see(tr?Box{l,r,t,b}:Box{t,b,l,r});
                ++l;
            }
        }
    }
    return ret;
}
// Exact sweep on nonnegative weights of rectangles that must be fully contained.
// For each row band, as r increases, maintain weights indexed by left endpoint.
inline Sol minGaps(int H,int W,vector<Gap> g,I goal){
    Sol ret;
    const bool tr=H>W;
    if(tr){std::swap(H,W);for(auto& e:g){auto [t,b,l,r]=e.box;e.box={l,r,t,b};}}
    vector<bool> starts(H,false),ends(H,false);
    vector<I> active(W);
    I total=0;
    for(auto&e:g){total+=e.delta;starts[e.box.t]=true;ends[e.box.b]=true;}
    if(total<goal)return ret;
    std::sort(g.begin(),g.end(),[](const Gap&a,const Gap&b){return a.box.r<b.box.r;});
    for(int t=0;t<H;t++)if(starts[t])for(int b=t;b<H;b++)if(ends[b]){
        if(ret.area&&b+1-t>=ret.area)break;
        int l=0;
        std::fill(active.begin(),active.end(),0);
        I s=0;
        for(auto& e:g){
            auto [y0,y1,x0,x1]=e.box;
            if(y0<t||y1>b||x0<l)continue;
            active[x0]+=e.delta;
            s+=e.delta;
            while(s>=goal){
                ret.see(tr?Box{l,x1,t,b}:Box{t,b,l,x1});
                s-=active[l++];
            }
        }
    }
    return ret;
}
