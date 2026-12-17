"""Explicit source repair experiments. Excluded from both unmodified build scores."""

import re


def snapshot_solver(code):
    """One possible interpretation of the incomplete stencil in case 5.

    Keep the upstream mathematical helpers. Remove unused device stubs,
    snapshot read dependencies and write three fields of the loaded vector.
    """
    code = (
        code[: code.index("// Tensor Core lift")]
        + code[code.index('extern "C" __launch_bounds__') :]
    )
    code = code.replace(
        "int Ni, float dt",
        "const float *rho_in, const float *pressure_in, int Ni, float dt",
    )
    start = code.index("__shared__")
    stop = code.index("float grad_rho =")
    code = (
        code[:start]
        + """
    if (!active) return;
    int idx = i * Ni * Ni + j * Ni + k;
    float grad_rho_x = (rho_in[idx+Ni*Ni]-rho_in[idx-Ni*Ni])*0.5f/dx;
    float grad_rho_y = (rho_in[idx+Ni]-rho_in[idx-Ni])*0.5f/dx;
    float grad_rho_z = (rho_in[idx+1]-rho_in[idx-1])*0.5f/dx;
    """
        + code[stop:]
    )
    code = code.replace(" P[(", " pressure_in[(")
    code, n = re.subn(
        r"q\[idx\*3 \+ (\d)\]", lambda m: "q[idx]." + "xyz"[int(m[1])], code
    )
    assert n == 3
    return code


def repair_sort(code):
    code, count = re.subn(
        r"for \(int i=0; i<num_of_inter; i\+\+\)(?=\s*\{\s*if \(vs\[i - 1\] > vs\[i\]\))",
        "for (int i=1; i<num_of_inter; i++)",
        code,
    )
    assert count == 1
    return code
