#include <metal_stdlib>
using namespace metal;

// C-order volume, third index contiguous. Each point owns its three positive edges.
kernel void classify(device int* counts, device int* cases, device const float* field,
                     device const int* table, constant int& ny,constant int& nz,
                     constant int& total,constant float& iso,uint tid [[thread_position_in_grid]]) {
    int i=int(tid), plane=ny*nz;
    bool x=i<total-plane, y=i%plane<plane-nz, z=i%nz<nz-1;
    bool center=field[i]>=iso;
    int edges=int(x && (field[i+plane]>=iso)!=center)
             +2*int(y && (field[i+nz]>=iso)!=center)
             +4*int(z && (field[i+1]>=iso)!=center);
    int code=0;
    if (x && y && z) {
        code=int(center)+2*int(field[i+plane]>=iso)+4*int(field[i+plane+nz]>=iso)
            +8*int(field[i+nz]>=iso)+16*int(field[i+1]>=iso)
            +32*int(field[i+plane+1]>=iso)+64*int(field[i+plane+nz+1]>=iso)
            +128*int(field[i+nz+1]>=iso);
    }
    cases[i]=edges+8*code;
    counts[i]=popcount(uint(edges));
    counts[total+i]=table[code*16+15];
}

kernel void emit_mesh(device float* vertices,device int* faces,device const int* offsets,
                      device const int* cases,device const float* field,device const int* table,
                      constant int& ny,constant int& nz,constant int& total,
                      constant float& iso,uint tid [[thread_position_in_grid]]) {
    int i=int(tid), c=cases[i], code=c>>3, edges=c&7;
    if (edges==0 && (code==0 || code==255)) return;
    int plane=ny*nz;
    int strides[3]={plane,nz,1};
    int v=offsets[i]-int(popcount(uint(edges)));
    for (int axis=0;axis<3;axis++) {
        if (edges & (1<<axis)) {
            float f=field[i], b=field[i+strides[axis]];
            float t=clamp((iso-f)/(b-f),0.f,1.f);
            float3 p=float3(i/plane,(i/nz)%ny,i%nz);
            p[axis]+=t;
            vertices[3*v]=p.x;
            vertices[3*v+1]=p.y;
            vertices[3*v+2]=p.z;
            ++v;
        }
    }
    // Classic lookup order. Reverse winding so normals point out of the high region.
    int start[12]={0,plane,nz,0,1,plane+1,nz+1,1,0,plane,plane+nz,nz};
    int axes[12]={0,1,0,1,0,1,0,1,2,2,2,2};
    int count=table[code*16+15], first=offsets[total+i]-count;
    for (int j=0;j<count*3;j++) {
        int e=table[code*16+j], point=i+start[e];
        int skip=(cases[point]&7) & (7<<axes[e]);
        faces[first*3+(j/3)*3+2-j%3]=offsets[point]-int(popcount(uint(skip)));
    }
}
