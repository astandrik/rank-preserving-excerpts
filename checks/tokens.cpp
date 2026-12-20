#include <algorithm>
#include <iostream>
#include <cstdint>
#include <vector>
#include <array>
#include <numeric>
#include <cmath>
#include <stdexcept>
using std::max;
using std::min;
using I=std::int64_t;
constexpr int cap=300;
constexpr I unit=I(1)<<48;
static inline I exact(float v){
    if(!(std::abs(v)<=2.0f))throw std::runtime_error("range");
    double z=double(v)*unit;
    if(double(I(z))!=z)throw std::runtime_error("precision");
    return I(z);
}
static inline void windowmax(const float* a, int n,int w,float* t){
    float x[cap],y[cap];
    for(int j=0;j<n;j+=w){
        int k=min(n,j+w);
        x[j]=a[j];y[k-1]=a[k-1];
        for(int i=j+1;i<k;i++)x[i]=max(x[i-1],a[i]);
        for(int i=k-1;i>j;i--)y[i-1]=max(y[i],a[i-1]);
    }
    for(int i=0;i<=n-w;i++)t[i]=max(x[i+w-1],y[i]);
}
static void tokenscore(const float* data,int m,int n,I* out,bool deep){
    if(n<=0||n>cap||m<1||m>64)throw std::runtime_error("unexpected dims");
    I base=0,events=0;
    alignas(64) I sums[2][cap]={},bounds[2][cap]={};
    const int widths[2]={(n+1)/2,(n+3)/4};
    for(int j=0;j<m;++j){
        const float* a=data+j*n;
        float left[cap],right[cap],t[cap];
        left[0]=a[0];right[n-1]=a[n-1];
        for(int i=1;i<n;i++)left[i]=max(left[i-1],a[i]);
        for(int i=n-1;i>0;i--)right[i-1]=max(right[i],a[i-1]);
        base+=exact(left[n-1]);
        for(int i=1;i<n;i++)events+=(left[i]>left[i-1])+(right[i-1]>right[i]);
        for(int j2=0;j2<2;j2++){
            int w=widths[j2];
            windowmax(a,n,w,t);
            for(int i=0;i+w<=n;i++){
                float upper=min(left[i+w-1],right[i]);
                if(t[i]>upper)throw std::runtime_error("screen underestimates token");
                if(deep && t[i]!=*std::max_element(a+i,a+i+w))throw std::runtime_error("window max failed");
                sums[j2][i]+=exact(t[i]);bounds[j2][i]+=exact(upper);
            }
        }
    }
    for(int k=0;k<2;k++){
        int N=n+1-widths[k];
        auto ptr=std::max_element(sums[k],sums[k]+N);
        I up=*std::max_element(bounds[k],bounds[k]+N);
        if(*ptr>up||up>base)throw std::runtime_error("score order");
        I v[]={base,*ptr,up,ptr-sums[k],N,events+m};
        std::copy(v,v+6,out+6*k);
    }
}
extern "C" int text_scores(int nq,int m,int n,const float* raw,I* out,int audit){
    try{for(int q=0;q<nq;++q)tokenscore(raw+q*n*m,m,n,out+12*q,audit&&q==0);}
    catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
    return 0;
}
