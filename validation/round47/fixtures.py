"""Small extensions with two independently computed block counts."""
from validation.round46.fixtures import SUM, DOT, ENERGY

DECL = "torch::Tensor partial(torch::Tensor x);"
COMPACT = SUM + """
torch::Tensor partial(torch::Tensor x) {
    const int n = x.numel();
    const int threads = 256;
    const int groups = (n + threads - 1) / threads;
    auto y = torch::empty({groups}, x.options());
    blocks<<<groups,threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}"""
BINARY = "torch::Tensor product(torch::Tensor left, torch::Tensor right);"
DIRECT = DOT + """
torch::Tensor product(torch::Tensor left, torch::Tensor right) {
    int length = left.numel();
    torch::Tensor v = torch::empty({(length+127)/128}, left.options());
    dotpair<<<(length+127)/128,128>>>(right.data_ptr<float>(),left.data_ptr<float>(),v.data_ptr<float>(),length);
    return v;
}"""
FILES = DECL + """
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("norm", &partial);
}"""
UNBOUNDED = ENERGY + """
torch::Tensor partial(torch::Tensor x) {
    int n = x.numel();
    int groups = (n+127)/128;
    auto v = torch::empty({groups}, x.options());
    energy<<<groups,128>>>(x.data_ptr<float>(),v.data_ptr<float>());
    return v;
}"""


def tree(values,width,combine):
    values=values.reshape(-1,width)
    while width>1:
        width//=2
        values=combine(values[:,:width],values[:,width:])
    return values[:,0]
