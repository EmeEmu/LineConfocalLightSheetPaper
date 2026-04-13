from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import shift as ndi_shift
from scipy.special import expit
from tqdm import tqdm


def estimate_rigid_drift(
    vid: np.ndarray,
    reference: np.ndarray | None = None,
    n_reference: int = 200,
    topk_reference: int = 20,
    n_reference_iter: int = 3,
    clip_percentiles: tuple[float, float] = (1.0, 99.0),
    smooth_sigma: float = 1.15,
    spatial_taper: float = 20.0,
    max_shift: float | int | tuple[int, int] = 0.1,
    subpixel: bool = True,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Estimate rigid translational drift for a movie.

    Parameters
    ----------
    vid : np.ndarray
        Movie with shape (time, height, width).
    reference : np.ndarray or None
        Reference image. If None, a reference is estimated from the movie.
    n_reference : int
        Number of frames sampled to build the reference.
    topk_reference : int
        Number of best-correlated sampled frames kept when building/refining
        the reference.
    n_reference_iter : int
        Number of reference refinement iterations.
    clip_percentiles : tuple[float, float]
        Percentiles used for clipping.
    smooth_sigma : float
        Fourier-domain Gaussian smoothing scale.
    spatial_taper : float
        Width of the sigmoid edge taper.
    max_shift : float, int, or tuple[int, int]
        Maximum allowed shift.
    subpixel : bool
        If True, refine the phase-correlation peak to subpixel precision.
    show_progress : bool
        If True, display progress bars.

    Returns
    -------
    np.ndarray
        Drift array of shape (time, 2), dtype float32.
        Each row is (dy, dx): the shift to apply to the frame.
    """
    vid = np.asarray(vid)
    if vid.ndim != 3:
        raise ValueError(
            f"`vid` must have shape (time, height, width), got {vid.shape}."
        )

    n_frames, Ly, Lx = vid.shape
    if n_frames == 0:
        raise ValueError("`vid` must contain at least one frame.")

    max_dy, max_dx = _parse_max_shift(max_shift=max_shift, shape=(Ly, Lx))

    if reference is None:
        reference = _build_reference_image(
            vid=vid,
            n_reference=n_reference,
            topk_reference=topk_reference,
            n_reference_iter=n_reference_iter,
            clip_percentiles=clip_percentiles,
            smooth_sigma=smooth_sigma,
            spatial_taper=spatial_taper,
            max_shift=(max_dy, max_dx),
            subpixel=subpixel,
            show_progress=show_progress,
        )
    else:
        reference = np.asarray(reference)
        if reference.shape != (Ly, Lx):
            raise ValueError(
                f"`reference` must have shape {(Ly, Lx)}, got {reference.shape}."
            )

    rmin, rmax = np.percentile(reference, clip_percentiles)
    mask = _make_sigmoid_mask((Ly, Lx), spatial_taper=spatial_taper)
    gauss_fft = _make_fourier_gaussian((Ly, Lx), sigma=smooth_sigma)
    ref_fft = _prepare_frame_fft(reference, rmin, rmax, mask, gauss_fft)

    drift = np.empty((n_frames, 2), dtype=np.float32)

    iterator = range(n_frames)
    if show_progress:
        iterator = tqdm(iterator, desc="Estimating rigid drift")

    for t in iterator:
        frame_fft = _prepare_frame_fft(vid[t], rmin, rmax, mask, gauss_fft)
        dy, dx, _ = _phasecorr_shift(
            ref_fft=ref_fft,
            frame_fft=frame_fft,
            max_shift=(max_dy, max_dx),
            subpixel=subpixel,
        )
        drift[t, 0] = dy
        drift[t, 1] = dx

    return drift


def smooth_rigid_drift(
    drift: np.ndarray,
    sigma: float = 2.0,
    robust: bool = False,
) -> np.ndarray:
    """
    Smooth drift over time.

    Parameters
    ----------
    drift : np.ndarray
        Array of shape (time, 2).
    sigma : float
        Gaussian sigma along the time axis.
    robust : bool
        If True, first clip large outliers using a MAD-based rule.

    Returns
    -------
    np.ndarray
        Smoothed drift array of shape (time, 2), dtype float32.
    """
    drift = np.asarray(drift, dtype=np.float32)
    if drift.ndim != 2 or drift.shape[1] != 2:
        raise ValueError(f"`drift` must have shape (time, 2), got {drift.shape}.")

    x = drift.copy()

    if robust:
        med = np.median(x, axis=0, keepdims=True)
        mad = np.median(np.abs(x - med), axis=0, keepdims=True)
        scale = 1.4826 * np.maximum(mad, 1e-6)
        lo = med - 5.0 * scale
        hi = med + 5.0 * scale
        x = np.clip(x, lo, hi)

    x[:, 0] = gaussian_filter1d(x[:, 0], sigma=sigma, mode="nearest")
    x[:, 1] = gaussian_filter1d(x[:, 1], sigma=sigma, mode="nearest")
    return x.astype(np.float32, copy=False)


def apply_rigid_drift(
    vid: np.ndarray,
    drift: np.ndarray,
    order: int = 1,
    cval: float = 0.0,
    output_dtype: np.dtype | None = None,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Apply rigid translational drift correction with zero-filled borders.

    Parameters
    ----------
    vid : np.ndarray
        Movie with shape (time, height, width).
    drift : np.ndarray
        Drift array with shape (time, 2). Each row is (dy, dx).
    order : int
        Interpolation order passed to scipy.ndimage.shift.
        order=1 is usually a good default for speed/noise tradeoff.
    cval : float
        Fill value outside the image after shifting.
    output_dtype : np.dtype or None
        Output dtype. If None, float32 is used for interpolated output.
    show_progress : bool
        If True, display a progress bar.

    Returns
    -------
    np.ndarray
        Drift-corrected movie with shape (time, height, width).

    Notes
    -----
    Unlike np.roll, this does not wrap pixels around the borders.
    Newly uncovered pixels are filled with `cval`.
    """
    vid = np.asarray(vid)
    drift = np.asarray(drift, dtype=np.float32)

    if vid.ndim != 3:
        raise ValueError(
            f"`vid` must have shape (time, height, width), got {vid.shape}."
        )
    if drift.shape != (vid.shape[0], 2):
        raise ValueError(
            f"`drift` must have shape {(vid.shape[0], 2)}, got {drift.shape}."
        )

    if output_dtype is None:
        output_dtype = np.float32

    out = np.empty(vid.shape, dtype=output_dtype)

    iterator = range(vid.shape[0])
    if show_progress:
        iterator = tqdm(iterator, desc="Applying rigid drift")

    for t in iterator:
        out[t] = ndi_shift(
            vid[t],
            shift=(float(drift[t, 0]), float(drift[t, 1])),
            order=order,
            mode="constant",
            cval=cval,
            prefilter=(order > 1),
        )

    return out


def apply_rigid_drift_multi(
    vids: np.ndarray,
    drift: np.ndarray,
    order: int = 1,
    cval: float = 0.0,
    output_dtype: np.dtype | None = None,
    memmap: bool = False,
    memmap_path: str | Path | None = None,
    memmap_mode: str = "w+",
    show_progress: bool = True,
) -> np.ndarray:
    """
    Apply rigid translational drift correction to multiple videos.

    Parameters
    ----------
    vids : np.ndarray
        Array of shape ``(n, time, height, width)``.
        The input may be a standard ndarray or a numpy.memmap.
    drift : np.ndarray
        Drift array of shape ``(time, 2)``.
        Each row is ``(dy, dx)``, i.e. the shift to apply to each frame.
    order : int, default=1
        Interpolation order passed to ``scipy.ndimage.shift``.
        ``order=1`` is usually a good default.
    cval : float, default=0.0
        Fill value used for pixels outside the image after shifting.
    output_dtype : np.dtype or None, default=None
        Output dtype. If ``None``, ``np.float32`` is used.
    memmap : bool, default=False
        If ``True``, allocate the output as a ``numpy.memmap``.
    memmap_path : str or Path or None, default=None
        Path to the memmap backing file. Required when ``memmap=True``.
    memmap_mode : str, default="w+"
        File mode passed to ``numpy.memmap``.
    show_progress : bool, default=True
        If ``True``, display a progress bar.

    Returns
    -------
    np.ndarray
        Corrected array of shape ``(n, time, height, width)``.
        If ``memmap=True``, the returned object is a ``numpy.memmap``.

    Notes
    -----
    - This function processes frames one at a time, which keeps RAM use low.
    - The same drift trace is applied to all videos.
    - Borders are zero-filled (or filled with ``cval``), not wrapped around.
    - The function assumes the last two axes are spatial axes, so it works
      with the convention used earlier where drift is applied as ``(dy, dx)``.
    """
    vids = np.asarray(vids)
    drift = np.asarray(drift, dtype=np.float32)

    if vids.ndim != 4:
        raise ValueError(
            f"`vids` must have shape (n, time, height, width), got {vids.shape}."
        )

    n_vids, n_time, height, width = vids.shape

    if drift.shape != (n_time, 2):
        raise ValueError(f"`drift` must have shape {(n_time, 2)}, got {drift.shape}.")

    if output_dtype is None:
        output_dtype = np.float32

    out = _allocate_like(
        shape=vids.shape,
        dtype=output_dtype,
        memmap=memmap,
        memmap_path=memmap_path,
        memmap_mode=memmap_mode,
    )

    total = n_vids * n_time
    iterator = range(total)
    if show_progress:
        iterator = tqdm(iterator, desc="Applying rigid drift to multiple videos")

    for k in iterator:
        i = k // n_time
        t = k % n_time

        out[i, t] = ndi_shift(
            vids[i, t],
            shift=(float(drift[t, 0]), float(drift[t, 1])),
            order=order,
            mode="constant",
            cval=cval,
            prefilter=(order > 1),
        )

    if isinstance(out, np.memmap):
        out.flush()

    return out


def apply_rigid_drift_single(
    img: np.ndarray,
    drift: np.ndarray,
    order: int = 1,
    cval: float = 0.0,
) -> np.ndarray:
    """
    Apply rigid translational drift correction to a single frame.

    Parameters
    ----------
    img : np.ndarray
        Array of shape ``(height, width)``.
        The image to be drift corrected.
    drift : np.ndarray
        Drift array of shape ``(2)``.
        The shift to apply to the image.
    order : int, default=1
        Interpolation order passed to ``scipy.ndimage.shift``.
        ``order=1`` is usually a good default.
    cval : float, default=0.0
        Fill value used for pixels outside the image after shifting.
    output_dtype : np.dtype or None, default=None
        Output dtype. If ``None``, ``np.float32`` is used.

    Returns
    -------
    np.ndarray
        Corrected image of shape ``(height, width)``.

    Notes
    -----
    - Borders are zero-filled (or filled with ``cval``), not wrapped around.
    """
    img = np.asarray(img)
    drift = np.asarray(drift, dtype=np.float32)

    if img.ndim != 2:
        raise ValueError(f"`img` must have shape (height, width), got {img.shape}.")

    if drift.shape != (2,):
        raise ValueError(f"`drift` must have shape {(2)}, got {drift.shape}.")

    return ndi_shift(
        img,
        shift=(float(drift[0]), float(drift[1])),
        order=order,
        mode="constant",
        cval=cval,
        prefilter=(order > 1),
    )


def _allocate_like(
    shape: tuple[int, ...],
    dtype: np.dtype,
    memmap: bool = False,
    memmap_path: str | Path | None = None,
    memmap_mode: str = "w+",
) -> np.ndarray:
    """
    Allocate an ndarray or memmap output array.
    """
    if not memmap:
        return np.empty(shape, dtype=dtype)

    if memmap_path is None:
        raise ValueError("memmap_path must be provided when memmap=True.")

    memmap_path = Path(memmap_path)
    memmap_path.parent.mkdir(parents=True, exist_ok=True)

    return np.memmap(
        filename=memmap_path,
        dtype=dtype,
        mode=memmap_mode,
        shape=shape,
    )


def _build_reference_image(
    vid: np.ndarray,
    n_reference: int,
    topk_reference: int,
    n_reference_iter: int,
    clip_percentiles: tuple[float, float],
    smooth_sigma: float,
    spatial_taper: float,
    max_shift: tuple[int, int],
    subpixel: bool,
    show_progress: bool,
) -> np.ndarray:
    T = vid.shape[0]
    n_reference = int(min(max(1, n_reference), T))
    sample_idx = np.linspace(0, T - 1, n_reference, dtype=int)
    sample_idx = np.unique(sample_idx)

    sample_frames = np.asarray(vid[sample_idx], dtype=np.float32)
    n_sample = sample_frames.shape[0]
    k = int(min(max(1, topk_reference), n_sample))

    X = np.stack(
        [
            _normalize_for_similarity(frame, clip_percentiles).ravel()
            for frame in sample_frames
        ],
        axis=0,
    )
    corr = X @ X.T
    topk_mean = np.partition(corr, kth=n_sample - k, axis=1)[:, -k:].mean(axis=1)
    best_idx = int(np.argmax(topk_mean))
    keep = np.argsort(corr[best_idx])[-k:]
    reference = sample_frames[keep].mean(axis=0)

    iterator = range(n_reference_iter)
    if show_progress and n_reference_iter > 0:
        iterator = tqdm(iterator, desc="Refining reference")

    for _ in iterator:
        rmin, rmax = np.percentile(reference, clip_percentiles)
        mask = _make_sigmoid_mask(reference.shape, spatial_taper=spatial_taper)
        gauss_fft = _make_fourier_gaussian(reference.shape, sigma=smooth_sigma)
        ref_fft = _prepare_frame_fft(reference, rmin, rmax, mask, gauss_fft)

        shifts = np.empty((n_sample, 2), dtype=np.float32)
        scores = np.empty(n_sample, dtype=np.float32)

        for i in range(n_sample):
            frame_fft = _prepare_frame_fft(
                sample_frames[i], rmin, rmax, mask, gauss_fft
            )
            dy, dx, peak = _phasecorr_shift(
                ref_fft=ref_fft,
                frame_fft=frame_fft,
                max_shift=max_shift,
                subpixel=subpixel,
            )
            shifts[i] = (dy, dx)
            scores[i] = peak

        keep = np.argsort(scores)[-k:]
        aligned = np.stack(
            [
                ndi_shift(
                    sample_frames[i],
                    shift=(float(shifts[i, 0]), float(shifts[i, 1])),
                    order=1,
                    mode="constant",
                    cval=0.0,
                    prefilter=False,
                )
                for i in keep
            ],
            axis=0,
        )
        reference = aligned.mean(axis=0)

    return reference.astype(np.float32, copy=False)


def _normalize_for_similarity(
    frame: np.ndarray,
    clip_percentiles: tuple[float, float],
    eps: float = 1e-12,
) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float32)
    lo, hi = np.percentile(frame, clip_percentiles)
    frame = np.clip(frame, lo, hi)
    frame = frame - frame.mean()
    norm = np.sqrt(np.sum(frame * frame))
    if norm < eps:
        return np.zeros_like(frame)
    return frame / norm


def _prepare_frame_fft(
    frame: np.ndarray,
    rmin: float,
    rmax: float,
    mask: np.ndarray,
    gauss_fft: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float32)
    frame = np.clip(frame, rmin, rmax)
    frame = frame - frame.mean()
    frame = frame * mask

    F = np.fft.fft2(frame)
    F /= np.maximum(np.abs(F), eps)
    F *= gauss_fft
    return F


def _phasecorr_shift(
    ref_fft: np.ndarray,
    frame_fft: np.ndarray,
    max_shift: tuple[int, int],
    subpixel: bool = True,
) -> tuple[float, float, float]:
    """
    Estimate the shift to apply to `frame` so it aligns to `reference`.
    """
    corr = np.fft.ifft2(ref_fft * np.conj(frame_fft)).real
    corr = np.fft.fftshift(corr)

    Ly, Lx = corr.shape
    cy, cx = Ly // 2, Lx // 2
    max_dy, max_dx = max_shift

    y0 = max(0, cy - max_dy)
    y1 = min(Ly, cy + max_dy + 1)
    x0 = max(0, cx - max_dx)
    x1 = min(Lx, cx + max_dx + 1)

    window = corr[y0:y1, x0:x1]
    iy, ix = np.unravel_index(np.argmax(window), window.shape)

    py = iy + y0
    px = ix + x0

    dy = float(py - cy)
    dx = float(px - cx)

    if subpixel:
        dy += _quadratic_peak_offset_1d(corr[:, px], py)
        dx += _quadratic_peak_offset_1d(corr[py, :], px)

    peak = float(corr[py, px])
    return dy, dx, peak


def _quadratic_peak_offset_1d(values: np.ndarray, i0: int) -> float:
    """
    Subpixel offset from a 3-point quadratic fit around a discrete peak.

    Returns a correction in [-0.5, 0.5] when possible.
    """
    if i0 <= 0 or i0 >= len(values) - 1:
        return 0.0

    ym1 = float(values[i0 - 1])
    y0 = float(values[i0])
    yp1 = float(values[i0 + 1])

    denom = ym1 - 2.0 * y0 + yp1
    if abs(denom) < 1e-12:
        return 0.0

    delta = 0.5 * (ym1 - yp1) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _make_sigmoid_mask(
    shape: tuple[int, int],
    spatial_taper: float,
) -> np.ndarray:
    Ly, Lx = shape
    yy, xx = np.meshgrid(np.arange(Ly), np.arange(Lx), indexing="ij")

    dist_to_edge = np.minimum.reduce(
        [
            yy,
            Ly - 1 - yy,
            xx,
            Lx - 1 - xx,
        ]
    ).astype(np.float32)

    taper = float(max(spatial_taper, 1e-3))
    slope = max(taper / 6.0, 1e-3)
    mask = expit((dist_to_edge - taper) / slope)

    return mask.astype(np.float32)


def _make_fourier_gaussian(
    shape: tuple[int, int],
    sigma: float,
) -> np.ndarray:
    Ly, Lx = shape
    fy = np.fft.fftfreq(Ly)[:, None]
    fx = np.fft.fftfreq(Lx)[None, :]
    radius2 = fy * fy + fx * fx

    sigma = float(max(sigma, 1e-6))
    gauss_fft = np.exp(-2.0 * (np.pi**2) * (sigma**2) * radius2)
    return gauss_fft.astype(np.float32)


def _parse_max_shift(
    max_shift: float | int | tuple[int, int],
    shape: tuple[int, int],
) -> tuple[int, int]:
    Ly, Lx = shape

    if isinstance(max_shift, tuple):
        if len(max_shift) != 2:
            raise ValueError(
                "If `max_shift` is a tuple, it must be `(max_dy, max_dx)`."
            )
        max_dy, max_dx = int(max_shift[0]), int(max_shift[1])
    elif isinstance(max_shift, float) and 0.0 < max_shift < 1.0:
        max_dy = int(np.ceil(Ly * max_shift))
        max_dx = int(np.ceil(Lx * max_shift))
    else:
        max_dy = int(max_shift)
        max_dx = int(max_shift)

    if max_dy < 0 or max_dx < 0:
        raise ValueError("`max_shift` must be non-negative.")

    return max_dy, max_dx
