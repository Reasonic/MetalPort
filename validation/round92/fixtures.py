"""Checked kernels with different device and host parameter orders."""
from validation.round90.fixtures import SOURCES as original, wrapper as base

DECL='torch::Tensor blend(float gain,torch::Tensor x,float limit,torch::Tensor z);'
SOURCES={}
for key,source in original.items():
    source=source.replace('const float* b,float* y','float cutoff,float* y,const float* b,float factor')
    if key=='plane':
        source=source.replace('v<0.0f','v<cutoff').replace('0.125f','factor')
    elif key=='shrink':
        source=source.replace('0.25f','cutoff').replace('r+b[i]','r*factor+b[i]')
    else:
        source=source.replace('0.5f','cutoff').replace('y[i]=a[i]','y[i]=a[i]*factor')
    SOURCES[key]=source


def wrapper(name):
    return (base(name).replace(original[name],SOURCES[name])
            .replace('torch::Tensor blend(torch::Tensor x,torch::Tensor z)',DECL[:-1])
            .replace('x.data_ptr<float>(),z.data_ptr<float>(),out.data_ptr<float>()',
                     'z.data_ptr<float>(),limit,out.data_ptr<float>(),x.data_ptr<float>(),gain'))


def units():
    return [wrapper(key).replace('blend','apply_'+key) for key in SOURCES]


EXPORTS='\n'.join(DECL.replace('blend','apply_'+key) for key in SOURCES)+'''
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
'''+''.join(f'm.def("run_{key}", &apply_{key});\n' for key in SOURCES)+'}'
