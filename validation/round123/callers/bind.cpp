#include <torch/extension.h>
torch::Tensor normalize(torch::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.def("apply",&normalize);
}
