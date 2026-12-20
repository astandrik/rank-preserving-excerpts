// Exact sums for every text interval via next-greater stacks and two prefix passes.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cmath>
using I=std::int64_t;
static I fx(float x){
    double y=double(x)*(I(1)<<55);
    if(std::abs(y)>double(I(1)<<56)||y!=double(I(y)))throw std::runtime_error("inexact input");
    return I(y);
}
static I plus(I a,I b){
    I r=0;
    if(__builtin_add_overflow(a,b,&r))throw std::runtime_error("overflow");
    return r;
}
extern "C" int interval(int n,int m,const float *s,const float *base,I *out){
    try{
        if(n<1||n>300||m<1||m>64)return 2;
        std::fill(out,out+n*n,0);
        I floor=0;
        int prev[300],stk[300];
        for(int i=0;i<m;i++){
            I reserve=fx(base[i]);
            floor=plus(floor,reserve);
            const auto* a=s+i*n;
            int cnt=0;
            for(int j=0;j<n;j++){
                while(cnt&&a[stk[cnt-1]]<a[j])cnt--;
                prev[j]=cnt?stk[cnt-1]+1:0;
                stk[cnt++]=j;
            }
            cnt=0;
            for(int j=n-1;j>=0;j--){
                while(cnt&&a[stk[cnt-1]]<=a[j])cnt--;
                int r=cnt?stk[cnt-1]:n;
                stk[cnt++]=j;
                if(a[j]<=base[i])continue;
                int l=prev[j];
                I z=fx(a[j])-reserve;
                // All [a,b] with l<=a<=j<=b<r take their leftmost maximum at j.
                out[l*n+j]=plus(out[l*n+j],z);
                if(j+1<n)out[(j+1)*n+j]=plus(out[(j+1)*n+j],-z);
                if(r<n)out[l*n+r]=plus(out[l*n+r],-z);
                if(j+1<n&&r<n)out[(j+1)*n+r]=plus(out[(j+1)*n+r],z);
            }
        }
        for(int l=0;l<n;l++){
            I running=0;
            for(int r=0;r<n;r++){
                running=plus(running,out[l*n+r]);
                out[l*n+r]=plus(running,l?out[(l-1)*n+r]:floor);
            }
        }
        return 0;
    }catch(...){return 1;}
}
