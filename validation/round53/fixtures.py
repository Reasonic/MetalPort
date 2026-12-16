"""Combine two pointwise functions and a reduction in a single extension."""
from validation.round33.fixtures import CPP, ONE, CU, UNARY, CALLER
from validation.round47.fixtures import DECL, COMPACT

BINDINGS=CPP+'\n'+DECL+'\n'+ONE+"""
PYBIND11_MODULE(TORCH_EXTENSION_NAME, api) {
    api.def("transform", &square);
    api.def("combine", &blend);
    api.def("reduce_blocks", &partial);
}"""
FILES={'extension.cpp':'#include <torch/extension.h>\n'+BINDINGS,
       'a.cu':CU,'b.cu':UNARY,'c.cu':'#include <torch/extension.h>\n'+COMPACT}


def write(root, files=FILES):
    root.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name in ('c.cu','a.cu','extension.cpp','b.cu'):
        path=root/name
        path.write_text(files[name])
        paths.append(str(path))
    return paths
