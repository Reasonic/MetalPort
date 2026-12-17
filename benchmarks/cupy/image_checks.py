"""CPU geometry and interpolation controls for three original GPU kernels."""

import torch
from torch.nn.functional import grid_sample


def images(large):
    n = 16 if large else 8
    img = torch.randn(n)
    field = torch.randn(n // 2)
    # A normalized texture coordinate u samples u * size - 0.5.
    x = torch.arange(n)
    u = (x / 2 - 0.5).clamp(0, len(field) - 1)
    disp = field[u.long()].lerp(field[u.ceil().long()], u - u.floor())
    p = (x - disp).clamp(0, n - 1)
    ref = img[p.long()].lerp(img[p.ceil().long()], p - p.floor())
    yield 177, {}, [torch.zeros_like(img), img, field, n], 0, ref, (1,), (32,)

    d = 4
    img = torch.randn(d, d, n)
    v = torch.randn(2, 2, n // 2, 4) * 0.35
    z, y, x = torch.meshgrid(
        torch.arange(d), torch.arange(d), torch.arange(n), indexing="ij"
    )
    dims = torch.tensor([n, d, d])
    xyz = torch.stack((x, y, z), -1).float()[None]

    def sample(a, grid):
        return grid_sample(
            a, grid, padding_mode="border", align_corners=False, mode="bilinear"
        )

    flow = sample(v.permute(3, 0, 1, 2)[None], 2 * xyz / dims - 1).permute(
        0, 2, 3, 4, 1
    )
    points = xyz - flow[..., [2, 1, 0]] + 0.5
    ref = sample(img[None, None], 2 * points / dims - 1)[0, 0]
    yield (
        56,
        {},
        [torch.zeros_like(img), img, v, n, d, d],
        0,
        ref,
        (n // 4, 1, 1),
        (4, 4, 4),
    )

    # Odd face sizes avoid ties between cube faces at the diagonals.
    s = 11 if large else 7
    h, w = s * 2, s * 4
    palette = torch.randint(0, 255, (6, 3), dtype=torch.uint8)
    faces = [color.expand(s, s, 3).clone() for color in palette]
    phi = (1 - torch.arange(h).double() / h)[:, None] * torch.pi
    theta = torch.arange(w).double() / w * 2 * torch.pi
    x, y, z = theta.cos() * phi.sin(), theta.sin() * phi.sin(), phi.cos().expand(h, w)
    which = torch.stack([-x, x, -z, z, y, -y]).argmax(0)
    ref = palette[which]
    yield (
        125,
        {},
        [*faces, torch.zeros_like(ref), h, w, s],
        6,
        ref,
        ((w + 7) // 8, (h + 7) // 8),
        (8, 8),
    )
