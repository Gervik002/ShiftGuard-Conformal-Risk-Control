"""GPU acquisition-shift corruptions for chest radiographs (batch, Bx1xHxW float in [0,1]).

Families (severity 1..3):
  clean   : identity
  photo   : smartphone photo of film/monitor + chat-app JPEG (CheXphoto-style synthetic transforms)
  lowdose : quantum noise + contrast loss (portable / low-dose acquisition)
  lowres  : down/up-sampling + heavy JPEG (legacy digitiser / forwarded image)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FAMILIES = ["clean", "photo", "lowdose", "lowres"]

_JPEG_Q = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)


def _dct_matrix(n: int = 8, device=None) -> torch.Tensor:
    k = torch.arange(n, dtype=torch.float32, device=device)
    m = torch.cos(math.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] *= 1 / math.sqrt(2)
    return m * math.sqrt(2 / n)


def jpeg_like(x: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    """Differentiable-free JPEG approximation: 8x8 block DCT quantisation with per-image quality."""
    b, _, h, w = x.shape
    d = _dct_matrix(8, x.device)
    q = quality.clamp(5, 95).float()
    scale = torch.where(q < 50, 5000 / q, 200 - 2 * q) / 100.0
    qt = (_JPEG_Q.to(x.device)[None] * scale[:, None, None]).clamp(min=1)  # b,8,8
    blocks = (x * 255 - 128).reshape(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)  # b,hb,wb,8,8
    coef = d @ blocks @ d.T
    coef = torch.round(coef / qt[:, None, None]) * qt[:, None, None]
    rec = d.T @ coef @ d
    rec = rec.permute(0, 1, 3, 2, 4).reshape(b, 1, h, w)
    return ((rec + 128) / 255).clamp(0, 1)


def gaussian_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-image Gaussian blur (sigma tensor of shape b)."""
    k = 9
    r = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    s = sigma.clamp(min=1e-3)[:, None]
    g = torch.exp(-(r[None] ** 2) / (2 * s ** 2))
    g = g / g.sum(1, keepdim=True)  # b,k
    b = x.shape[0]
    xp = F.pad(x, (k // 2, k // 2, k // 2, k // 2), mode="reflect")
    xp = xp.reshape(1, b, *xp.shape[2:])
    xh = F.conv2d(xp, g[:, None, None, :], groups=b)
    xv = F.conv2d(xh, g[:, None, :, None], groups=b)
    return xv.reshape(b, 1, *x.shape[2:])


def _u(b, lo, hi, gen, dev):
    return lo + (hi - lo) * torch.rand(b, generator=gen, device=dev)


def photo(x, sev, gen):
    b, _, h, w = x.shape
    dev = x.device
    s = sev.float()
    # viewing angle: rotation / shear / scale / translation
    ang = _u(b, -1, 1, gen, dev) * 3 * s * math.pi / 180
    sh = _u(b, -1, 1, gen, dev) * 0.04 * s
    sc = 1 - _u(b, 0, 1, gen, dev) * 0.05 * s
    tx, ty = _u(b, -1, 1, gen, dev) * 0.03 * s, _u(b, -1, 1, gen, dev) * 0.03 * s
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = sc * torch.cos(ang)
    theta[:, 0, 1] = -sc * torch.sin(ang) + sh
    theta[:, 1, 0] = sc * torch.sin(ang)
    theta[:, 1, 1] = sc * torch.cos(ang)
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=dev), torch.linspace(-1, 1, w, device=dev), indexing="ij")
    # glare blob
    cx, cy = _u(b, -0.8, 0.8, gen, dev), _u(b, -0.8, 0.8, gen, dev)
    sg = _u(b, 0.25, 0.5, gen, dev)
    amp = _u(b, 0.5, 1.0, gen, dev) * 0.12 * s
    blob = torch.exp(-((xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2) / (2 * sg[:, None, None] ** 2))
    x = x + amp[:, None, None, None] * blob[:, None]
    # moire (screen photo)
    fr = _u(b, 20, 45, gen, dev)
    th = _u(b, 0, math.pi, gen, dev)
    pat = torch.sin(fr[:, None, None] * (xx[None] * torch.cos(th)[:, None, None] + yy[None] * torch.sin(th)[:, None, None]))
    x = x + (0.015 * s)[:, None, None, None] * pat[:, None]
    # vignetting + gamma
    vig = 1 - (0.08 * s)[:, None, None] * (xx[None] ** 2 + yy[None] ** 2) / 2
    x = x * vig[:, None]
    g = torch.exp(_u(b, -1, 1, gen, dev) * 0.15 * s)
    x = x.clamp(1e-4, 1) ** g[:, None, None, None]
    x = gaussian_blur(x, 0.35 * s)
    q = 75 - 18 * s + _u(b, -5, 5, gen, dev)
    return jpeg_like(x.clamp(0, 1), q)


def lowdose(x, sev, gen):
    s = sev.float()
    c = 1 - 0.12 * s
    x = 0.5 + (x - 0.5) * c[:, None, None, None]
    x = gaussian_blur(x, 0.25 * s)
    sigma = 0.025 * s
    noise = torch.randn(x.shape, generator=gen, device=x.device)
    x = x + sigma[:, None, None, None] * torch.sqrt(x.clamp(min=0) + 0.05) * noise
    return x.clamp(0, 1)


def lowres(x, sev, gen):
    b, _, h, w = x.shape
    out = torch.empty_like(x)
    for f in (1, 2, 3):
        m = sev == f
        if m.any():
            fac = 2 ** f
            small = F.interpolate(x[m], size=(h // fac, w // fac), mode="area")
            out[m] = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    q = 70 - 15 * sev.float() + _u(b, -5, 5, gen, x.device)
    return jpeg_like(out.clamp(0, 1), q)


_FN = {"photo": photo, "lowdose": lowdose, "lowres": lowres}


def apply_mixture(x: torch.Tensor, fam: torch.Tensor, sev: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """fam: long tensor of family index (into FAMILIES); sev: long tensor 1..3."""
    out = x.clone()
    for i, name in enumerate(FAMILIES[1:], start=1):
        m = fam == i
        if m.any():
            out[m] = _FN[name](x[m], sev[m], gen)
    return out


def sample_assignment(n: int, mix: dict, sev_probs: dict, gen: torch.Generator, device="cpu"):
    """mix: {family: prob}; sev_probs: {1:p,2:p,3:p}. Returns (fam, sev) long tensors."""
    fp = torch.tensor([mix.get(f, 0.0) for f in FAMILIES], dtype=torch.float32)
    sp = torch.tensor([sev_probs.get(k, 0.0) for k in (1, 2, 3)], dtype=torch.float32)
    fam = torch.multinomial(fp / fp.sum(), n, replacement=True, generator=gen)
    sev = torch.multinomial(sp / sp.sum(), n, replacement=True, generator=gen) + 1
    return fam.to(device), sev.to(device)


# Deployment scenarios (source = training hospital; targets = deployment sites)
SCENARIOS = {
    "source": ({"clean": .80, "photo": .07, "lowdose": .07, "lowres": .06}, {1: .5, 2: .5}),
    "T1_rural_tele": ({"clean": .20, "photo": .60, "lowdose": .10, "lowres": .10}, {1: .2, 2: .5, 3: .3}),
    "T2_portable_icu": ({"clean": .30, "photo": .05, "lowdose": .60, "lowres": .05}, {1: .2, 2: .5, 3: .3}),
    "T3_mild": ({"clean": .60, "photo": .20, "lowdose": .10, "lowres": .10}, {1: .5, 2: .5}),
    "T4_extreme_photo": ({"photo": 1.0}, {3: 1.0}),
}
