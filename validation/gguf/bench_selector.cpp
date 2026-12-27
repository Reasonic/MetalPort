// CPU-only exactness and timing probe for the optional greedy worker.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#endif
#include "select_scores.h"
using Row = std::vector<float>;
using Selector = int (*)(const float *, int);
static int reference(const float *x, int n) {
    int id=-1;
    float top=-INFINITY;
    for(int i=0;i<n;++i) {
        if(x[i]>top) { top=x[i]; id=i; }
        else if(std::isnan(x[i])) throw std::runtime_error("invalid score");
    }
    if(id<0 || !std::isfinite(top)) throw std::runtime_error("no valid token");
    return id;
}
static int outcome(Selector f, const Row &row) {
    try { return f(row.data(), int(row.size())); }
    catch(const std::runtime_error &) { return -1; }
}
static void test(std::mt19937 &g) {
    auto check=[](const Row &x) {
        if(outcome(reference,x)!=outcome(mp_select_scores,x))
            throw std::runtime_error("argmax mismatch");
    };
    check({});
    for(int n: {1,15,255,256,257,511,512,513,1024,65536,248321}) {
        Row x(n,-INFINITY);
        check(x);
        x.front()=-0.f; x.back()=0.f; check(x);
        x.back()=std::numeric_limits<float>::denorm_min(); check(x);
        for(int k=0;k<30;++k) {
            for(float &v:x) v=float(g()%101)-50;
            check(x);
            int p=g()%n;
            for(float v: {NAN,-NAN,INFINITY,-INFINITY,std::numeric_limits<float>::signaling_NaN()}) {
                x[p]=v; check(x);
            }
        }
    }
}
#ifdef __APPLE__
static double run(Selector f,const std::vector<Row> &rows) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    int total=0;
    auto start=std::chrono::steady_clock::now();
    for (int j=0;j<32;++j) {
        const auto &x=rows[j%rows.size()];
        CC_SHA256_Update(&ctx,x.data(),CC_LONG(x.size()*sizeof(float)));
        total+=f(x.data(),int(x.size()));
    }
    static volatile int sink;
    sink=total;
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/32;
}
#endif
int main(int argc,char**) {
    std::mt19937 g(42);
    test(g);
    puts("exact selector edge cases passed");
#ifdef __APPLE__
    if(argc>1) for(int n:{65536,248320}) {
        std::vector<Row> rows(32, Row(n));
        for(Row &x:rows) for(auto &v:x) v=float(g()%100000);
        for(int i=0;i<5;++i) {
            double a,b;
            if(i%2==0) { a=run(reference,rows); b=run(mp_select_scores,rows); }
            else { b=run(mp_select_scores,rows); a=run(reference,rows); }
            printf("%d digest + argmax us per row %.2f -> %.2f saved %.2f\n",n,a,b,a-b);
        }
    }
#endif
}
