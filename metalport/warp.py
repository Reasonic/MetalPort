"""Border padding for optical flow on MPS versions that only accept zero padding."""
from torch.nn import functional as F


def sample_flow(x, grid, padding_mode="zeros"):
    """Bilinear 2D flow in normalized, corner-aligned coordinates."""
    if padding_mode == "border" and x.device.type == "mps":
        # With align_corners=True, +/-1 are the centers of the last valid pixels.
        grid = grid.clamp(-1, 1)
        padding_mode = "zeros"
    return F.grid_sample(x, grid, mode="bilinear", padding_mode=padding_mode,
                         align_corners=True)
