#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma METAL fp math_mode(safe)
// One SIMD group owns eight queries. Load sixteen keys at a time and
// update the row normalizer and numerator without storing a score matrix.
using Mat = simdgroup_float8x8;
#define D (WIDTH / 8)
kernel void tiled(device const T *q, device const T *k, device const T *v,
                  device T *out, constant uint &m, constant uint &n,
                  constant uint &ratio, constant float &scale,
                  constant int &left, constant int &right,
#if MASKED
                  device const uchar *mask, constant uint &heads,
#elif SPARSE
                  device const int *ptr, device const int *cols,
                  constant uint &heads, constant uint &block,
#endif
                  uint id [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {
    // Each row is distributed over four lanes differing in bits 0 and 3.
    uint row=(lane&16)/4+(lane&6)/2, col=(lane&8)/2+2*(lane&1);
    uint groups=(m+7)/8, head=id/groups, i=(id%groups)*8;
    uint qbase=(head*groups*8+i)*WIDTH;
    uint kvbase=(head/ratio)*((n+15)/16*16)*WIDTH;
    Input query[D];
    Mat result[D];
    #pragma unroll
    for(int x=0;x<D;x++){
        simdgroup_load(query[x],q+qbase+8*x,WIDTH);
        result[x]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    float high=-INFINITY, total=0;
    int offset=int(i)+int(n)-int(m);
    int center=offset+int(row);
#if SPARSE
    uint index=(head/heads)*((m+block-1)/block)+i/block;
    int first=ptr[index], last=ptr[index+1];
    for(int tile=first;tile<last;tile++){
        int begin=cols[tile]*int(block), end=min(begin+int(block),int(n));
#else
    {
#if PLAIN
        int begin=0, end=int(n);
#else
        int begin=left<0 ? 0 : max(offset-left,0)/16*16;
        int end=right<0 ? int(n) : min(offset+8+right,int(n));
#endif
#endif
        for(int j=begin;j<end;j+=16){
#if !PLAIN
            if(right>=0 && j>offset+7+right) break;
#endif
#if MASKED
            bool enabled[4];
            bool live=false;
            uint mo=((head/heads)*m+min(i+row,m-1))*n;
            for(int t=0;t<4;t++){
                uint key=uint(j)+col+(t/2)*8+t%2;
                enabled[t]=key<n && mask[mo+key]!=0;
                live=live || enabled[t];
            }
            if(!simd_any(live)) continue;
#endif
            Mat score[2];
            for(int t=0;t<2;t++) score[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
            #pragma unroll
            for(int x=0;x<D;x++){
                #pragma unroll
                for(int t=0;t<2;t++){
                    Input key;
                    simdgroup_load(key,k+kvbase+(j+t*8)*WIDTH+8*x,WIDTH,ulong2(0),true);
                    simdgroup_multiply_accumulate(score[t],query[x],key,score[t]);
                }
            }
            float peak=high;
            #pragma unroll
            for(int t=0;t<2;t++){
                for(int p=0;p<2;p++){
                    int pos=j+t*8+int(col)+p;
                    float s=score[t].thread_elements()[p]*scale;
#if MASKED
                    if(!enabled[t*2+p]) s=-INFINITY;
#endif
#if !PLAIN
                    if(pos>=int(n) || (left>=0 && pos<center-left) ||
                       (right>=0 && pos>center+right)) s=-INFINITY;
#endif
                    score[t].thread_elements()[p]=s;
                    peak=max(peak,s);
                }
            }
            peak=max(peak,simd_shuffle_xor(peak,1));
            peak=max(peak,simd_shuffle_xor(peak,8));
            float safe=peak==-INFINITY ? 0.f : peak;
            float adjust=precise::exp(high-safe), sum=0.f;
            #pragma unroll
            for(int t=0;t<2;t++){
                for(int p=0;p<2;p++){
                    float w=precise::exp(score[t].thread_elements()[p]-safe);
                    score[t].thread_elements()[p]=w;
                    sum+=w;
                }
            }
            sum+=simd_shuffle_xor(sum,1);
            sum+=simd_shuffle_xor(sum,8);
            high=peak;
            total=total*adjust+sum;
            #pragma unroll
            for(int x=0;x<D;x++){
                result[x].thread_elements()[0]*=adjust;
                result[x].thread_elements()[1]*=adjust;
                #pragma unroll
                for(int t=0;t<2;t++){
                    Mat val;
                    uint pos=kvbase+(j+t*8+row)*WIDTH+8*x+col;
                    val.thread_elements()[0]=float(v[pos]);
                    val.thread_elements()[1]=float(v[pos+1]);
                    simdgroup_multiply_accumulate(result[x],score[t],val,result[x]);
                }
            }
        }
    }
    if(i+row<m){
        for(int x=0;x<D;x++){
            uint pos=(head*m+i+row)*WIDTH+8*x+col;
            for(int p=0;p<2;p++)
                out[pos+p]=total>0 ? T(result[x].thread_elements()[p]/total) : T(0.f);
        }
    }
}
