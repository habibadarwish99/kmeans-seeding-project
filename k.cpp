#include <bits/stdc++.h>
using namespace std;
static inline double sqdist(const double* a, const double* b, size_t d){
    double s=0; for(size_t j=0;j<d;j++){ double t=a[j]-b[j]; s+=t*t; } return s;
}
int main(){
    size_t n=10000, k=25, d=15; mt19937_64 r(1); normal_distribution<double> N(0,1);
    vector<double> X(n*d), C(k*d);
    for(auto& x:X) x=N(r);
    for(auto& c:C) c=N(r);
    double tot=0; auto t0=chrono::steady_clock::now();
    for(int rep=0; rep<100; rep++)
        for(size_t i=0;i<n;i++){
            const double* x=&X[i*d]; double bd=sqdist(x,&C[0],d);
            for(size_t c=1;c<k;c++){ double t=sqdist(x,&C[c*d],d); if(t<bd) bd=t; }
            tot+=bd;
        }
    auto t1=chrono::steady_clock::now();
    printf("one pass: %.3f ms (checksum %g)\n", chrono::duration<double,milli>(t1-t0).count()/100, tot);
}
