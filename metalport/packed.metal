#include <metal_stdlib>
using namespace metal;

// Restore row-major [output,input] weights directly from the packed checkpoint.
kernel void unpack4(device float *out, device const uint *words, device const uint *zero,
                    device const float *scales, device const int *groups,
                    constant int &k,constant int &n,constant int &format,
                    constant int &single,uint index [[thread_position_in_grid]]) {
    uint row=index%k, col=index/k, group=groups[row];
    uint word,lane,z,s=group*n+col;
    if (format==2) {
        uint i=4*(col%8)+(row%8)/2;
        uint slot=4*((col/8)%2)+2*((row/8)%2)+row%2;
        word=(row/16)*(2*n)+(col/64)*128+i*4+(col/16)%4;
        lane=(slot%2)*4+slot/2;
        z=8;
        s=single ? (s/32)*32+((s%8)/2)*8+((s/8)%4)*2+s%2
                 : (s/64)*64+(s%8)*8+(s%64)/8;
    } else {
        uint packed_col=format==0 ? col%8 : (col%2)*4+(col%8)/2;
        word=format==0 ? (row/8)*n+col : row*(n/8)+col/8;
        lane=format==0 ? row%8 : packed_col;
        z=((zero[group*(n/8)+col/8]>>(4*packed_col))&15u)+(format==0 ? 1u : 0u);
    }
    int value=int((words[word]>>(4*lane))&15u)-int(z);
    out[index]=float(value)*scales[s];
}
