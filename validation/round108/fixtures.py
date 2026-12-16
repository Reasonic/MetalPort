"""Local FP32 activation kernels sharing a two-step saturation guard."""
DECL='torch::Tensor activate(torch::Tensor x);'
GATE='''extern "C" __global__ void act(const float* src, float* dst, int n) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n) return;
    const float x=src[i];
    float gate=x+3.0f;
    if(gate<0.0f) gate=0.0f;
    if(gate>6.0f) { gate=6.0f; }
    dst[i]=gate*0.1666666716337204f;
}'''
SWISH=GATE.replace('dst[i]=gate','dst[i]=x*gate')
HOST='''
torch::Tensor activate(torch::Tensor x) {
    auto result=torch::empty_like(x);
    const int n=x.numel();
    act<<<(n+127)/128,128>>>(x.data_ptr<float>(),result.data_ptr<float>(),n);
    return result;
}'''
