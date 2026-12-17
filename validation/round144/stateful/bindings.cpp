#include <torch/extension.h>
#include <pybind11/pybind11.h>

torch::Tensor affine(torch::Tensor x, torch::Tensor bias, float gain);
torch::Tensor rotate(torch::Tensor x, int shift);

class Shift {
    int offset;
public:
    Shift(int k): offset(k) {}
    torch::Tensor apply(torch::Tensor x) const { return rotate(x, offset); }
};

class Projection {
    float gain;
    torch::Tensor bias;
public:
    Projection(torch::Tensor b, float g): gain(g), bias(b) {}
    torch::Tensor forward(torch::Tensor x) const { return affine(x, bias, gain); }
    torch::Tensor reverse(torch::Tensor x) const { return affine(bias, x, gain); }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Shift>(m, "Roll")
        .def(py::init<int>())
        .def("forward", &Shift::apply);
    py::class_<Projection>(m, "Projection")
        .def(py::init<torch::Tensor,float>())
        .def("affine", &Projection::forward)
        .def("reverse", &Projection::reverse);
    m.def("rotate", &rotate);
}
