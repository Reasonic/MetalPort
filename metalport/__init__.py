"""PyTorch inference porting utilities. Inspection does not import PyTorch."""


def enable(device="mps", *, root=None):
    """Redirect CUDA placement in this thread. Pass a project root for new imports."""
    from .placement import Compatibility
    return Compatibility(device, root)


def disable():
    """End the current compatibility session, if any."""
    from .placement import disable as stop
    stop()
