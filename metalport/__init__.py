"""PyTorch inference porting utilities. Inspection does not import PyTorch."""


def enable(device="mps", *, root=None, placement="dynamic", tune_metal=False, exact_fp32_inputs=False):
    """Redirect CUDA placement in this thread. Pass a project root for new imports."""
    from .placement import Compatibility
    return Compatibility(device, root, placement, tune_metal=tune_metal, exact_fp32_inputs=exact_fp32_inputs)


def disable():
    """End the current compatibility session, if any."""
    from .placement import disable as stop
    stop()
