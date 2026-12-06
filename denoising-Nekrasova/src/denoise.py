"""Сравнение Перона-Малика, дробной GL-схемы и Non-Local Means

Параметры подбираются на validation, итоговые метрики — на test
(без использования чистого эталона при выборе параметров)
Режим --oracle сохраняет старую оценку «подбор по эталону на той же картинке».

Сопряжённый GL-оператор учитывает граничные вклады replicate.
"""
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_nl_means, estimate_sigma

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class Sample:
    dataset: str
    name: str
    clean: np.ndarray
    noisy: np.ndarray
    sigma: float
    split: str = "test"  # "val" or "test"
    pm: np.ndarray | None = None
    pm_iters: int | None = None
    pm_kappa: float | None = None
    nlm: np.ndarray | None = None
    nlm_h: float | None = None
    frac_by_alpha: dict[float, np.ndarray] = field(default_factory=dict)
    frac_params: dict[float, tuple[int, float]] = field(default_factory=dict)


def discover_images(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def choose_files(root: Path, count: int, seed: int) -> list[Path]:
    files = discover_images(root)
    if len(files) < count:
        raise RuntimeError(f"Found only {len(files)} images in {root}; need {count}.")
    rng = random.Random(seed)
    return sorted(rng.sample(files, count))


def split_val_test(paths: list[Path], val_count: int, seed: int) -> tuple[list[Path], list[Path]]:
    """Split paths into validation and test (no overlap)."""
    if val_count < 1:
        raise ValueError("val_count must be >= 1")
    if val_count >= len(paths):
        raise ValueError(f"val_count={val_count} must be < number of images ({len(paths)})")
    rng = random.Random(seed)
    shuffled = paths[:]
    rng.shuffle(shuffled)
    val = sorted(shuffled[:val_count])
    test = sorted(shuffled[val_count:])
    return val, test


def read_rgb(path: Path, max_side: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale < 1.0:
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32)


def add_gaussian_noise(clean: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, clean.shape).astype(np.float32)
    return np.clip(clean + noise, 0.0, 255.0).astype(np.float32)


def _np_shift_prev(x: np.ndarray, k: int, axis: int) -> np.ndarray:
    """x shifted so out[..., i] = x[..., max(i-k, 0)] along axis (replicate)."""
    if k <= 0:
        return x.copy()
    pad = [(0, 0)] * x.ndim
    pad[axis] = (k, 0)
    padded = np.pad(x, pad, mode="edge")
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, x.shape[axis])
    return padded[tuple(sl)]


def _np_shift_next(x: np.ndarray, k: int, axis: int) -> np.ndarray:
    """out[..., i] = x[..., min(i+k, n-1)] along axis (replicate)."""
    if k <= 0:
        return x.copy()
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, k)
    padded = np.pad(x, pad, mode="edge")
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(k, k + x.shape[axis])
    return padded[tuple(sl)]


def _np_adjoint_shift_prev(p: np.ndarray, k: int, axis: int) -> np.ndarray:
    """NumPy adjoint of _np_shift_prev (replicate left/up)."""
    out = np.zeros_like(p)
    n = p.shape[axis]
    limit = min(k, n)
    if limit <= 0:
        return out
    # boundary accumulation into index 0
    take = [slice(None)] * p.ndim
    take[axis] = slice(0, limit)
    put0 = [slice(None)] * p.ndim
    put0[axis] = 0
    out[tuple(put0)] = p[tuple(take)].sum(axis=axis)
    # scatter p[..., j+k] -> out[..., j]
    if k < n:
        src = [slice(None)] * p.ndim
        src[axis] = slice(k, None)
        dst = [slice(None)] * p.ndim
        dst[axis] = slice(0, n - k)
        out[tuple(dst)] += p[tuple(src)]
    return out


# Torch wrappers keep the adjoint test API (C,H,W) intact.
def shift_prev(x: torch.Tensor, k: int, dim: str) -> torch.Tensor:
    axis = -1 if dim == "x" else -2
    return torch.from_numpy(_np_shift_prev(x.detach().cpu().numpy(), k, axis)).to(
        dtype=x.dtype, device=x.device
    )


def shift_next(x: torch.Tensor, k: int, dim: str) -> torch.Tensor:
    axis = -1 if dim == "x" else -2
    return torch.from_numpy(_np_shift_next(x.detach().cpu().numpy(), k, axis)).to(
        dtype=x.dtype, device=x.device
    )


def adjoint_shift_prev(p: torch.Tensor, k: int, dim: str) -> torch.Tensor:
    axis = -1 if dim == "x" else -2
    return torch.from_numpy(
        _np_adjoint_shift_prev(p.detach().cpu().numpy(), k, axis)
    ).to(dtype=p.dtype, device=p.device)


def perona_malik_repo_style(image: np.ndarray, iterations: int = 30,
                            dt: float = 0.14, kappa: float = 30.0) -> np.ndarray:
    """8-neighbour PM; vectorized over directions with NumPy (H,W,C layout)."""
    u = np.asarray(image, dtype=np.float32).copy()
    # (dy, dx, weight): axis0=y, axis1=x
    dirs = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 0.5), (-1, 1, 0.5), (1, -1, 0.5), (1, 1, 0.5),
    )
    kappa2 = float(kappa) * float(kappa)
    for _ in range(iterations):
        # Pad once per iteration: 1 pixel on each side (replicate)
        padded = np.pad(u, ((1, 1), (1, 1), (0, 0)), mode="edge")
        terms = np.zeros_like(u)
        for dy, dx, factor in dirs:
            # neighbor window aligned with original u
            nb = padded[1 + dy:1 + dy + u.shape[0], 1 + dx:1 + dx + u.shape[1], :]
            diff = nb - u
            # magnitude averaged over channels -> (H,W,1)
            mag2 = np.mean(diff * diff, axis=2, keepdims=True)
            conductance = 1.0 / (1.0 + mag2 / kappa2)
            terms += factor * conductance * diff
        u = np.clip(u + dt * terms, 0.0, 255.0)
    return u.astype(np.float32)


def gl_weights(alpha: float, K: int) -> torch.Tensor:
    coeff = np.empty(K + 1, dtype=np.float64)
    coeff[0] = 1.0
    for k in range(1, K + 1):
        coeff[k] = coeff[k - 1] * (1.0 - (alpha + 1.0) / k)
    lag = -coeff[1:]
    ks = np.arange(1, K + 1, dtype=np.float64)
    scale = float((lag * ks).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid GL weights for alpha={alpha}, K={K}")
    return torch.from_numpy((lag / scale).astype(np.float32))


def _gl_weights_np(alpha: float, K: int) -> np.ndarray:
    return gl_weights(alpha, K).numpy()


def gl_gradient(u: torch.Tensor, weights: torch.Tensor, dim: str) -> torch.Tensor:
    """G u = (sum w) u - sum w_k shift_prev(u,k); NumPy backend, torch API."""
    axis = -1 if dim == "x" else -2
    arr = u.detach().cpu().numpy()
    w = weights.detach().cpu().numpy().astype(np.float64)
    out = (float(w.sum()) * arr).astype(np.float64)
    for k, wk in enumerate(w, start=1):
        if wk == 0.0:
            continue
        out -= wk * _np_shift_prev(arr, k, axis)
    return torch.from_numpy(out.astype(np.float32)).to(dtype=u.dtype, device=u.device)


def gl_adjoint(flux: torch.Tensor, weights: torch.Tensor, dim: str) -> torch.Tensor:
    """Adjoint of gl_gradient via adjoint_shift_prev (replicate boundaries)."""
    axis = -1 if dim == "x" else -2
    arr = flux.detach().cpu().numpy()
    w = weights.detach().cpu().numpy().astype(np.float64)
    out = (float(w.sum()) * arr).astype(np.float64)
    for k, wk in enumerate(w, start=1):
        if wk == 0.0:
            continue
        out -= wk * _np_adjoint_shift_prev(arr, k, axis)
    return torch.from_numpy(out.astype(np.float32)).to(
        dtype=flux.dtype, device=flux.device
    )


def test_gl_adjoint(rtol: float = 1e-5, atol: float = 1e-5) -> None:
    """Check <G u, p> == <u, Adj p> on both axes for several (alpha, K)."""
    torch.manual_seed(0)
    cases = [
        (1.0, 1),
        (0.5, 3),
        (0.8, 5),
        (1.0, 5),
    ]
    # 1D hand check from the review: u=(1,2,4), p=(0,1,3), alpha=1, K=1
    # Layout is (C, H, W) as in the diffusion loops; vary along W (dim="x").
    u1 = torch.tensor([[[1.0, 2.0, 4.0]]])  # 1 x 1 x 3
    p1 = torch.tensor([[[0.0, 1.0, 3.0]]])
    w1 = gl_weights(1.0, 1)
    gu = gl_gradient(u1, w1, "x")
    adj = gl_adjoint(p1, w1, "x")
    lhs = float((gu * p1).sum())
    rhs = float((u1 * adj).sum())
    if abs(lhs - rhs) > atol + rtol * abs(lhs):
        raise AssertionError(
            f"1D hand check failed: <Gu,p>={lhs}, <u,Adj p>={rhs} (expected equal, ~7)"
        )
    if abs(lhs - 7.0) > 1e-4:
        raise AssertionError(f"1D hand check: expected <Gu,p>=7, got {lhs}")

    for alpha, K in cases:
        weights = gl_weights(alpha, K)
        for dim, shape in [("x", (2, 5, 9)), ("y", (2, 9, 5))]:
            u = torch.randn(*shape)
            p = torch.randn(*shape)
            gu = gl_gradient(u, weights, dim)
            adj = gl_adjoint(p, weights, dim)
            lhs = float((gu * p).sum())
            rhs = float((u * adj).sum())
            if abs(lhs - rhs) > atol + rtol * max(1.0, abs(lhs)):
                raise AssertionError(
                    f"Adjoint identity failed for alpha={alpha}, K={K}, dim={dim}: "
                    f"<Gu,p>={lhs}, <u,Adj p>={rhs}"
                )
    print("test_gl_adjoint: OK (hand check + random tensors on x/y)")


def _gl_grad_np(u: np.ndarray, weights: np.ndarray, axis: int) -> np.ndarray:
    """G u along axis for array shaped (H, W, C)."""
    out = float(weights.sum()) * u
    for k, wk in enumerate(weights, start=1):
        if wk == 0.0:
            continue
        out = out - wk * _np_shift_prev(u, k, axis)
    return out


def _gl_adj_np(flux: np.ndarray, weights: np.ndarray, axis: int) -> np.ndarray:
    out = float(weights.sum()) * flux
    for k, wk in enumerate(weights, start=1):
        if wk == 0.0:
            continue
        out = out - wk * _np_adjoint_shift_prev(flux, k, axis)
    return out


def fractional_anisotropic_diffusion(image: np.ndarray, alpha: float, K: int = 5,
                                      iterations: int = 20, dt: float = 0.12,
                                      kappa: float = 30.0) -> np.ndarray:
    """Finite-mask GL diffusion; pure NumPy (H,W,C), correct replicate adjoint."""
    u = np.asarray(image, dtype=np.float32).copy()
    weights = _gl_weights_np(alpha, K).astype(np.float64)
    kappa2 = float(kappa) * float(kappa)
    for _ in range(iterations):
        gx = _gl_grad_np(u, weights, axis=1)  # x / width
        gy = _gl_grad_np(u, weights, axis=0)  # y / height
        mag2 = np.mean(gx * gx + gy * gy, axis=2, keepdims=True)
        conductance = 1.0 / (1.0 + mag2 / kappa2)
        fx = conductance * gx
        fy = conductance * gy
        div = _gl_adj_np(fx, weights, axis=1) + _gl_adj_np(fy, weights, axis=0)
        u = np.clip(u - dt * div, 0.0, 255.0)
    return u.astype(np.float32)


def metrics(clean: np.ndarray, estimate: np.ndarray) -> tuple[float, float]:
    est = np.clip(estimate, 0.0, 255.0).astype(np.float32)
    p = float(peak_signal_noise_ratio(clean, est, data_range=255.0))
    s = float(structural_similarity(clean, est, data_range=255.0, channel_axis=-1))
    return p, s


def non_local_means(image: np.ndarray, h: float,
                    patch_size: int = 5, patch_distance: int = 6) -> np.ndarray:
    img = np.clip(image, 0.0, 255.0).astype(np.float64) / 255.0
    out = denoise_nl_means(
        img, h=float(h), fast_mode=True,
        patch_size=patch_size, patch_distance=patch_distance, channel_axis=-1,
    )
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.float32)


def estimate_noise_sigma01(noisy: np.ndarray) -> float:
    img01 = np.clip(noisy, 0.0, 255.0).astype(np.float64) / 255.0
    return max(float(np.mean(estimate_sigma(img01, channel_axis=-1))), 1e-4)


# parameter selection on a validation set (uses clean only on val)

def select_pm_params(val_samples: list[Sample], iter_grid: list[int],
                     kappa_grid: list[float]) -> tuple[int, float]:
    best_psnr = -1.0
    best = (iter_grid[0], kappa_grid[0])
    for it in iter_grid:
        for kappa in kappa_grid:
            scores = []
            for s in val_samples:
                out = perona_malik_repo_style(s.noisy, iterations=it, kappa=kappa)
                scores.append(metrics(s.clean, out)[0])
            mean_p = float(np.mean(scores))
            if mean_p > best_psnr:
                best_psnr = mean_p
                best = (it, kappa)
    return best


def select_frac_params(val_samples: list[Sample], alpha: float, K: int,
                       iter_grid: list[int], kappa_grid: list[float]) -> tuple[int, float]:
    best_psnr = -1.0
    best = (iter_grid[0], kappa_grid[0])
    for it in iter_grid:
        for kappa in kappa_grid:
            scores = []
            for s in val_samples:
                out = fractional_anisotropic_diffusion(
                    s.noisy, alpha, K=K, iterations=it, kappa=kappa,
                )
                scores.append(metrics(s.clean, out)[0])
            mean_p = float(np.mean(scores))
            if mean_p > best_psnr:
                best_psnr = mean_p
                best = (it, kappa)
    return best


def select_nlm_factor(val_samples: list[Sample], h_factors: list[float]) -> float:
    best_psnr = -1.0
    best_factor = h_factors[0]
    for factor in h_factors:
        scores = []
        for s in val_samples:
            h = factor * estimate_noise_sigma01(s.noisy)
            out = non_local_means(s.noisy, h=h)
            scores.append(metrics(s.clean, out)[0])
        mean_p = float(np.mean(scores))
        if mean_p > best_psnr:
            best_psnr = mean_p
            best_factor = factor
    return best_factor


#  optional oracle (per-image tuning with clean) for comparison tables 

def oracle_pm(noisy, clean, iter_grid, kappa_grid):
    best_psnr, best_ssim = -1.0, 0.0
    best_img, best_it, best_k = noisy, iter_grid[0], kappa_grid[0]
    for it in iter_grid:
        for kappa in kappa_grid:
            out = perona_malik_repo_style(noisy, iterations=it, kappa=kappa)
            p, s = metrics(clean, out)
            if p > best_psnr:
                best_psnr, best_ssim, best_img, best_it, best_k = p, s, out, it, kappa
    return best_img, best_it, best_k, best_psnr, best_ssim


def oracle_frac(noisy, clean, alpha, K, iter_grid, kappa_grid):
    best_psnr, best_ssim = -1.0, 0.0
    best_img, best_it, best_k = noisy, iter_grid[0], kappa_grid[0]
    for it in iter_grid:
        for kappa in kappa_grid:
            out = fractional_anisotropic_diffusion(
                noisy, alpha, K=K, iterations=it, kappa=kappa,
            )
            p, s = metrics(clean, out)
            if p > best_psnr:
                best_psnr, best_ssim, best_img, best_it, best_k = p, s, out, it, kappa
    return best_img, best_it, best_k, best_psnr, best_ssim


def oracle_nlm(noisy, clean, h_factors):
    sigma_est = estimate_noise_sigma01(noisy)
    best_psnr, best_ssim = -1.0, 0.0
    best_img, best_h = noisy, sigma_est
    for factor in h_factors:
        h = factor * sigma_est
        out = non_local_means(noisy, h=h)
        p, s = metrics(clean, out)
        if p > best_psnr:
            best_psnr, best_ssim, best_img, best_h = p, s, out, h
    return best_img, best_h, best_psnr, best_ssim


def add_row(rows, sample, method, alpha, estimate, iters="", kappa="", h="",
            protocol="test"):
    p, s = metrics(sample.clean, estimate)
    rows.append({
        "dataset": sample.dataset,
        "dataset_label": "BSD500 photos" if sample.dataset == "BSD500" else "DTD textures",
        "image": sample.name,
        "split": sample.split,
        "protocol": protocol,
        "sigma": sample.sigma,
        "method": method,
        "alpha": alpha,
        "iterations": iters,
        "kappa": kappa,
        "h": h,
        "psnr": p,
        "ssim": s,
    })


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0.0, 255.0).astype(np.uint8)


def save_comparison(sample: Sample, alpha: float, out_dir: Path) -> None:
    assert sample.pm is not None and sample.nlm is not None
    assert alpha in sample.frac_by_alpha
    frac = sample.frac_by_alpha[alpha]
    titles = [
        "Clean",
        f"Noisy sigma={sample.sigma:g}",
        f"NLM (h={sample.nlm_h:.3g})",
        f"PM (it={sample.pm_iters}, kappa={sample.pm_kappa:g})",
        f"Frac GL alpha={alpha:g} (it={sample.frac_params[alpha][0]}, kappa={sample.frac_params[alpha][1]:g})",
    ]
    imgs = [sample.clean, sample.noisy, sample.nlm, sample.pm, frac]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.0), constrained_layout=True)
    for ax, title, im in zip(axes, titles, imgs):
        ax.imshow(to_uint8(im))
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    name = Path(sample.name).stem
    fig.suptitle(f"{sample.dataset} sigma={sample.sigma:g}: {name}", fontsize=11)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    fig.savefig(
        out_dir / f"comparison_{sample.dataset}_s{sample.sigma:g}_{safe_name}.jpg",
        dpi=140, format="jpg",
    )
    plt.close(fig)


def save_curve(rows, metric_name, sigma, out_path, protocol="test"):
    groups = ["BSD500 photos", "DTD textures"]
    colors = {"BSD500 photos": "C0", "DTD textures": "C1"}
    styles = {"BSD500 photos": "o-", "DTD textures": "s-"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)

    for group in groups:
        subset = [r for r in rows
                  if r["dataset_label"] == group and r["method"] == "Fractional GL"
                  and float(r["sigma"]) == sigma and r["protocol"] == protocol]
        by_alpha: dict[float, list[float]] = {}
        for r in subset:
            by_alpha.setdefault(float(r["alpha"]), []).append(float(r[metric_name]))
        if not by_alpha:
            continue
        xs = sorted(by_alpha)
        ys = [float(np.mean(by_alpha[x])) for x in xs]
        ax.plot(xs, ys, styles[group], color=colors[group],
                linewidth=2, markersize=5, label=group)

    for method, ls, label_suffix in [
        ("Noisy", "--", "noisy"),
        ("Perona-Malik", "-", "PM"),
        ("Non-Local Means", ":", "NLM"),
    ]:
        for group in groups:
            vals = [float(r[metric_name]) for r in rows
                    if r["dataset_label"] == group and r["method"] == method
                    and float(r["sigma"]) == sigma and r["protocol"] == protocol]
            if vals:
                ax.axhline(float(np.mean(vals)), color=colors[group],
                           linestyle=ls, linewidth=1.4,
                           label=f"{group} — {label_suffix}")

    ax.set_xlabel("Fractional order alpha")
    ax.set_ylabel("PSNR (dB)" if metric_name == "psnr" else "SSIM")
    ax.set_title(f"{metric_name.upper()} vs alpha (sigma={sigma:g}, protocol={protocol})")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.savefig(out_path, dpi=160, format="jpg")
    plt.close(fig)


def load_samples(dataset: str, paths: list[Path], split: str, sigma: float,
                 max_side: int, seed: int) -> list[Sample]:
    samples = []
    for i, path in enumerate(paths):
        clean = read_rgb(path, max_side)
        noisy = add_gaussian_noise(
            clean, sigma,
            seed + 1000 * (1 if dataset == "BSD500" else 2) + i + int(sigma * 10),
        )
        samples.append(Sample(dataset, path.name, clean, noisy, sigma=sigma, split=split))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bsd_dir", type=Path, default=Path("./data/bsd"))
    parser.add_argument("--dtd_dir", type=Path, default=Path("./data/dtd"))
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    parser.add_argument("--count", type=int, default=5,
                        help="Total images per dataset before val/test split")
    parser.add_argument("--val_count", type=int, default=2,
                        help="Validation images per dataset (rest go to test)")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[25.0])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max_side", type=int, default=384)
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--show_alpha", type=float, default=0.8)
    parser.add_argument("--pm_iters", type=int, nargs="+", default=[5, 10, 15, 25, 35])
    parser.add_argument("--pm_kappas", type=float, nargs="+",
                        default=[15.0, 20.0, 25.0, 35.0, 50.0])
    parser.add_argument("--frac_iters", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--frac_kappas", type=float, nargs="+",
                        default=[15.0, 20.0, 25.0, 35.0, 50.0])
    parser.add_argument("--nlm_h_factors", type=float, nargs="+",
                        default=[0.5, 0.8, 1.0, 1.2, 1.5])
    parser.add_argument("--oracle", action="store_true",
                        help="Also write per-image oracle metrics (tuning on the same image)")
    parser.add_argument("--self_test", action="store_true",
                        help="Run GL adjoint identity tests and exit")
    args = parser.parse_args()

    if args.self_test:
        test_gl_adjoint()
        return

    # Always run adjoint tests once before the experiment
    test_gl_adjoint()

    if args.count < 2 or args.val_count < 1 or args.val_count >= args.count:
        parser.error("need count >= 2 and 1 <= val_count < count")
    if args.max_side < 16 or args.K < 1:
        parser.error("max_side >= 16 and K >= 1 required")
    if not args.alphas or any(not (0.0 < a <= 1.0) for a in args.alphas):
        parser.error("all alpha values must be in (0, 1]")
    if args.show_alpha not in args.alphas:
        parser.error("--show_alpha must be one of --alphas")
    if not args.sigmas or any(s <= 0 for s in args.sigmas):
        parser.error("sigma values must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bsd_all = choose_files(args.bsd_dir, args.count, args.seed)
    dtd_all = choose_files(args.dtd_dir, args.count, args.seed + 1)
    bsd_val, bsd_test = split_val_test(bsd_all, args.val_count, args.seed + 10)
    dtd_val, dtd_test = split_val_test(dtd_all, args.val_count, args.seed + 11)

    print(f"BSD500: {len(bsd_val)} val + {len(bsd_test)} test")
    print(f"DTD:    {len(dtd_val)} val + {len(dtd_test)} test")
    print(f"Sigmas: {args.sigmas}; alphas: {args.alphas}; K={args.K}")
    print("Protocol: select params on val (mean PSNR), evaluate on test.\n")

    rows: list[dict] = []

    for sigma in args.sigmas:
        print(f"=== sigma = {sigma:g} ===")
        val_bsd = load_samples("BSD500", bsd_val, "val", sigma, args.max_side, args.seed)
        val_dtd = load_samples("DTD", dtd_val, "val", sigma, args.max_side, args.seed + 50)
        test_bsd = load_samples("BSD500", bsd_test, "test", sigma, args.max_side, args.seed + 100)
        test_dtd = load_samples("DTD", dtd_test, "test", sigma, args.max_side, args.seed + 150)

        
        selected: dict[str, dict] = {}
        for dlabel, val_list in [("BSD500", val_bsd), ("DTD", val_dtd)]:
            print(f"  Selecting params on {dlabel} val ({len(val_list)} images)...")
            pm_it, pm_k = select_pm_params(val_list, args.pm_iters, args.pm_kappas)
            nlm_factor = select_nlm_factor(val_list, args.nlm_h_factors)
            frac_sel: dict[float, tuple[int, float]] = {}
            for alpha in args.alphas:
                frac_sel[alpha] = select_frac_params(
                    val_list, alpha, args.K, args.frac_iters, args.frac_kappas,
                )
            selected[dlabel] = {
                "pm": (pm_it, pm_k),
                "nlm_factor": nlm_factor,
                "frac": frac_sel,
            }
            print(f"    PM: it={pm_it}, kappa={pm_k:g}")
            print(f"    NLM factor={nlm_factor:g}")
            for a, (fi, fk) in frac_sel.items():
                print(f"    Frac alpha={a:g}: it={fi}, kappa={fk:g}")

        # evaluate on test with frozen params
        for sample in test_bsd + test_dtd:
            print(f"  [test] {sample.dataset}/{sample.name}", flush=True)
            sel = selected[sample.dataset]
            pm_it, pm_k = sel["pm"]
            nlm_factor = sel["nlm_factor"]

            add_row(rows, sample, "Noisy", "", sample.noisy, protocol="test")

            h = nlm_factor * estimate_noise_sigma01(sample.noisy)
            nlm_img = non_local_means(sample.noisy, h=h)
            sample.nlm, sample.nlm_h = nlm_img, h
            add_row(rows, sample, "Non-Local Means", "", nlm_img, h=h, protocol="test")

            pm_img = perona_malik_repo_style(sample.noisy, iterations=pm_it, kappa=pm_k)
            sample.pm, sample.pm_iters, sample.pm_kappa = pm_img, pm_it, pm_k
            add_row(rows, sample, "Perona-Malik", "", pm_img,
                    iters=pm_it, kappa=pm_k, protocol="test")

            for alpha in args.alphas:
                fi, fk = sel["frac"][alpha]
                frac_img = fractional_anisotropic_diffusion(
                    sample.noisy, alpha, K=args.K, iterations=fi, kappa=fk,
                )
                sample.frac_by_alpha[alpha] = frac_img
                sample.frac_params[alpha] = (fi, fk)
                add_row(rows, sample, "Fractional GL", alpha, frac_img,
                        iters=fi, kappa=fk, protocol="test")

            save_comparison(sample, args.show_alpha, args.out_dir)

            if args.oracle:
                o_nlm, o_h, _, _ = oracle_nlm(sample.noisy, sample.clean, args.nlm_h_factors)
                add_row(rows, sample, "Non-Local Means", "", o_nlm, h=o_h, protocol="oracle")
                o_pm, o_it, o_k, _, _ = oracle_pm(
                    sample.noisy, sample.clean, args.pm_iters, args.pm_kappas,
                )
                add_row(rows, sample, "Perona-Malik", "", o_pm,
                        iters=o_it, kappa=o_k, protocol="oracle")
                for alpha in args.alphas:
                    o_f, oi, ok, _, _ = oracle_frac(
                        sample.noisy, sample.clean, alpha, args.K,
                        args.frac_iters, args.frac_kappas,
                    )
                    add_row(rows, sample, "Fractional GL", alpha, o_f,
                            iters=oi, kappa=ok, protocol="oracle")

        save_curve(rows, "psnr", sigma, args.out_dir / f"psnr_vs_alpha_s{sigma:g}.jpg")
        save_curve(rows, "ssim", sigma, args.out_dir / f"ssim_vs_alpha_s{sigma:g}.jpg")

    csv_path = args.out_dir / "metrics.csv"
    fieldnames = [
        "dataset", "dataset_label", "image", "split", "protocol", "sigma",
        "method", "alpha", "iterations", "kappa", "h", "psnr", "ssim",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 72)
    print("Mean TEST metrics (params frozen from validation)")
    print("=" * 72)
    for sigma in args.sigmas:
        print(f"\n--- sigma = {sigma:g} ---")
        for dlabel in ["BSD500 photos", "DTD textures"]:
            print(f"  {dlabel}")
            for method in ["Noisy", "Non-Local Means", "Perona-Malik"]:
                subset = [r for r in rows
                          if r["dataset_label"] == dlabel and r["method"] == method
                          and float(r["sigma"]) == sigma and r["protocol"] == "test"]
                if subset:
                    print(f"    {method:18s}: PSNR={np.mean([r['psnr'] for r in subset]):6.2f}  "
                          f"SSIM={np.mean([r['ssim'] for r in subset]):.4f}")
            for alpha in args.alphas:
                subset = [r for r in rows
                          if r["dataset_label"] == dlabel and r["method"] == "Fractional GL"
                          and float(r["alpha"]) == alpha and float(r["sigma"]) == sigma
                          and r["protocol"] == "test"]
                if subset:
                    print(f"    Frac alpha={alpha:g}     : PSNR={np.mean([r['psnr'] for r in subset]):6.2f}  "
                          f"SSIM={np.mean([r['ssim'] for r in subset]):.4f}")

    if args.oracle:
        print("\n(Oracle per-image metrics are in metrics.csv with protocol=oracle)")

    print(f"\nSaved: {csv_path}")
    print(f"       curves and comparison_*.jpg in {args.out_dir}")


if __name__ == "__main__":
    main()
