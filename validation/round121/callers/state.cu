extern "C" __global__ void state(const int *input,int *out,int n,int rounds) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    unsigned a=input[i], b=i;
    for(int t=0;t<rounds;++t) {
        unsigned old=a;
        switch((a^t)&7u){
            case 0: a+=3*b; break;
            case 1: a=b; break;
            case 2: a>>=3; break;
            case 3: a^=t*17; break;
            case 4: a=(a<<4)+b; break;
            default: a+=i; break;
        }
        b=old;
    }
    out[i]=int(a&0x7fffffffu);
}
