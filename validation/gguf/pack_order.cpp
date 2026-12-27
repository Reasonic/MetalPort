// Standalone CPU experiment. Compare exact Q5_K copies using the same plane
// offsets as the Metal builder. No GPU, model weights or model code required.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

template<size_t Span, bool Transpose, int Mode>
static void pack(const uint8_t *src, uint8_t *dst, size_t nb, size_t rows) {
    const size_t count=nb*rows;
    auto write=[&](size_t r,size_t k) {
        size_t id=Transpose ? k*rows+r : r*nb+k;
        const uint8_t *p=src+176*(r*nb+k);
        memcpy(dst+16*id,p,16);
        memcpy(dst+16*count+32*id,p+16,32);
        for(size_t off=0;off<128;off+=Span)
            memcpy(dst+(48+off)*count+id*Span,p+48+off,Span);
    };
    if constexpr(Mode==0) {
        for(size_t i=0;i<count;++i) write(i/nb,i%nb);
    } else if constexpr(Mode==1) {
        for(size_t r=0;r<rows;++r) for(size_t k=0;k<nb;++k) write(r,k);
    } else if constexpr(Mode==2) {
        for(size_t k=0;k<nb;++k) for(size_t r=0;r<rows;++r) write(r,k);
    } else {
        for(size_t base=0;base<rows;base+=Mode)
            for(size_t k=0;k<nb;++k)
                for(size_t r=base;r<std::min(rows,base+Mode);++r) write(r,k);
    }
}

template<size_t Span,bool Transpose>
static bool check(size_t width,size_t rows) {
    using clock=std::chrono::steady_clock;
    using fn=void(*)(const uint8_t*,uint8_t*,size_t,size_t);
    const fn methods[]={pack<Span,Transpose,0>,pack<Span,Transpose,1>,
        pack<Span,Transpose,2>,pack<Span,Transpose,8>,pack<Span,Transpose,16>,
        pack<Span,Transpose,32>,pack<Span,Transpose,64>,pack<Span,Transpose,128>};
    const size_t nb=width/256, count=nb*rows, bytes=176*count;
    std::vector<uint8_t> src(bytes),out(bytes),reference(bytes);
    std::mt19937 gen(82351);
    for(auto &v:src) v=uint8_t(gen());
    // Byte oracle independent of the bulk copies.
    for(size_t i=0;i<count;++i) {
        size_t j=Transpose ? i%nb*rows+i/nb : i;
        for(size_t b=0;b<176;++b) {
            size_t stride=b<16 ? 16 : b<48 ? 32 : Span;
            size_t plane=b<16 ? 0 : b<48 ? 16 : 48+(b-48)/Span*Span;
            reference[plane*count+j*stride+b-plane]=src[i*176+b];
        }
    }
    for(int round=-2;round<16;++round) {
        for(int j=0;j<8;++j) {
            int mode=((round%2 ? 7-j : j)+(round+2)/2)%8;
            std::fill(out.begin(),out.end(),0);
            auto start=clock::now();
            methods[mode](src.data(),out.data(),nb,rows);
            auto ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
            if(out!=reference) return false;
            if(round>=0) printf("%zu %zu %zu %d %d %d %.6f\n",width,rows,Span,int(Transpose),round,mode,ms);
        }
    }
    return true;
}
int main(){
    for(auto n:{std::pair<size_t,size_t>{2048,12288},{1536,8960},{1280,777},{4096,2048},{1024,8256}}) {
        if(!check<128,true>(n.first,n.second) || !check<16,false>(n.first,n.second)) return 1;
    }
}
