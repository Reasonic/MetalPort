extern "C" __global__ void votes(const int *x,int *y,int *workspace) {
    unsigned t=threadIdx.x+blockIdx.x*blockDim.x;
    unsigned lane=t%32;
    unsigned g=t/32;
    unsigned active=__activemask();
    int flag=x[t]>0;
    unsigned bits=__ballot_sync(active,flag);
    int any=__any_sync(active,flag);
    int all=__all_sync(active,flag);
    int hi=31-__clz(bits);
    if(flag)atomicOr(&workspace[g],int(1u<<lane));
    if(!lane) y[g]=hi+128*any+1024*all;
}
