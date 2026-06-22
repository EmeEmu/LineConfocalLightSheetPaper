from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import ants
import numpy as np
import zarr
from skimage.transform import downscale_local_mean
from tqdm import tqdm
from zarr.codecs import BloscCodec, BloscShuffle

from . import io
from .drift_correction import apply_rigid_drift_single
from .framegrabbers import DcimgFrameGrabber, DoubleGrabber
from .registration import apply_ants_transform


def create_doublecam_zarr(
    zarr_path: str | Path,
    shape: tuple[int, int, int, int, int],
    tchunk: int,
    overwrite: bool = False,
    compressor: BloscCodec | None = None,
) -> zarr.Array:
    """
    Create a Zarr array for data shaped (2, Z, T, X, Y).

    Parameters
    ----------
    zarr_path : str or Path
        Path to the .zarr directory.
    shape : tuple[int, int, int, int, int]
        Full array shape as (2, Z, T, X, Y).
    tchunk : int
        Desired chunk length along T. Chunks will be (1, 1, tchunk, X, Y).
        The optimal value given the total number of frames will be
        computed by `_find_best_chunking`.
    overwrite : bool, default=False
        Whether to overwrite an existing store.
    compressor : BloscCodec or None, default=None
        Compressor to use. If None, uses a balanced Blosc+zstd setup.

    Returns
    -------
    zarr.Array
        Newly created Zarr array.
    """
    c, z, t, x, y = map(int, shape)
    if c != 2:
        raise ValueError(f"Expected first dimension to be 2, got {c}.")
    if tchunk <= 0:
        raise ValueError("tchunk must be > 0.")
    tchunk = _find_best_chunking(t, tchunk)

    chunks = (1, 1, int(tchunk), int(x), int(y))

    if compressor is None:
        compressor = BloscCodec(
            cname="zstd",
            clevel=3,
            shuffle=BloscShuffle.shuffle,
        )

    arr = zarr.create_array(
        store=str(zarr_path),
        shape=shape,
        chunks=chunks,
        dtype="uint16",
        zarr_format=3,
        compressors=compressor,
        fill_value=0,
        overwrite=overwrite,
        config={"write_empty_chunks": True},
    )
    return arr


def _find_best_chunking(nb_frames, target=10):
    ttt = np.arange(target // 2, target * 2)
    tts = []
    for tt in ttt:
        if np.gcd(nb_frames, tt) == tt:
            tts.append(tt)
    tts = np.array(tts)
    return int(tts[np.argmin(np.abs(tts - target))])


def run_tasks_with_zarr_progress(
    tasks,
    worker,
    zarr_path: str | Path,
    poll_interval: float = 0.5,
    max_workers: int | None = None,
    desc: str = "Writing zarr",
):
    """
    Run ProcessPoolExecutor tasks while displaying a live tqdm bar based on
    zarr_array.nchunks_initialized.

    Parameters
    ----------
    tasks : iterable
        Iterable of task objects passed to `worker`.
    worker : callable
        Top-level pickleable function executed in each worker process.
    zarr_path : str or Path
        Path to the existing zarr array.
    poll_interval : float, default=0.5
        Time in seconds between progress polls.
    max_workers : int or None, default=None
        Number of worker processes for ProcessPoolExecutor.
    desc : str, default="Writing zarr"
        tqdm description.

    Returns
    -------
    list
        Results returned by the worker calls.

    Notes
    -----
    - The bar tracks `nchunks_initialized`, so it is most meaningful when each
      write initializes previously empty chunks.
    - If tasks overwrite already-written chunks, the bar will not advance for
      those writes.
    """
    zarr_path = str(zarr_path)
    arr = zarr.open_array(zarr_path, mode="r")

    total = arr.nchunks
    initial = arr.nchunks_initialized

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(worker, task) for task in tasks]

        with tqdm(total=total, initial=initial, desc=desc) as pbar:
            last = initial

            while True:
                current = arr.nchunks_initialized
                if current > last:
                    pbar.update(current - last)
                    last = current

                if all(f.done() for f in futures):
                    break

                time.sleep(poll_interval)

            # final refresh in case the last poll missed a few writes
            current = arr.nchunks_initialized
            if current > last:
                pbar.update(current - last)

        # propagate worker exceptions
        results = [f.result() for f in futures]

    return results


def worker_doublecam(params):
    basepath, zout = params

    # getting paths
    h5path = basepath.with_suffix(".h5")
    assert h5path.exists(), f"worker @[{str(basepath)},z={zout}] .h5 doesn't exist"
    zarrpath = Path(io.read_hdf5_dataset(h5path, "/Brain/DoubleStack/path"))
    assert zarrpath.exists(), f"worker @[{str(basepath)},z={zout}] .zarr doesn't exist"

    # getting preprocessing params
    zin = io.read_hdf5_dataset(h5path, "/Brain/Preprocessing/z_order")[zout]
    transform = io.ants_affine2d_from_dict(
        io.read_hdf5_group(h5path, f"/Brain/Preprocessing/registration_z={zin}")
    )
    mirroraxis = io.read_hdf5_dataset(h5path, "/Brain/Preprocessing/mirroraxis")
    drift = io.read_hdf5_dataset(h5path, "/Brain/Preprocessing/drift")

    # getting input data
    fg1 = DcimgFrameGrabber(
        io.read_hdf5_dataset(h5path, "imaging_params/CAM1/raw_path"),
        idx_offset=0,
    )
    fg2 = DcimgFrameGrabber(
        io.read_hdf5_dataset(h5path, "imaging_params/CAM2/raw_path"),
        idx_offset=io.read_hdf5_dataset(h5path, "imaging_params/CAM2/cam1_offset"),
    )
    dfg = DoubleGrabber(fg1, fg2)
    grabber = dfg.get_minigrabber_t(int(zin))

    # getting destination array
    arr = zarr.open_array(zarrpath, mode="r+")

    # processing and storing
    for t in range(1, fg1.nCycles):
        img1, img2 = grabber(t)
        img2_mapped = apply_ants_transform(
            transform,
            fixed=ants.from_numpy(img1),
            moving=ants.from_numpy(img2),
            mirroraxis=mirroraxis,
        ).numpy()
        arr[0, zout, t, :, :] = apply_rigid_drift_single(
            img=img1,
            drift=drift[t],
        )
        arr[1, zout, t, :, :] = apply_rigid_drift_single(
            img=img2_mapped,
            drift=drift[t],
        )


@dataclass(frozen=True)
class DownscaleTask:
    src_path: str
    dst_path: str
    factor: int
    channel: int
    out_layer: int
    src_layer: int
    out_t0: int
    out_t1: int
    src_timepoints: tuple[int, ...]
    out_x0: int
    out_x1: int
    out_y0: int
    out_y1: int
    roi_x0: int
    roi_x1: int
    roi_y0: int
    roi_y1: int
    out_dtype: str
    cval: float


def _normalize_indices(
    sel: None | slice | range | Sequence[int] | np.ndarray,
    n: int,
    name: str,
) -> tuple[int, ...]:
    if sel is None:
        return tuple(range(n))

    if isinstance(sel, slice):
        return tuple(range(*sel.indices(n)))

    if isinstance(sel, range):
        idx = tuple(sel)
    else:
        idx = tuple(int(i) for i in sel)

    normalized = []
    for i in idx:
        if i < 0:
            i += n
        if i < 0 or i >= n:
            raise IndexError(f"{name} index {i} is out of bounds for size {n}.")
        normalized.append(i)

    return tuple(normalized)


def _normalize_roi(
    roi: None | tuple[int, int, int, int] | tuple[slice, slice],
    x_size: int,
    y_size: int,
) -> tuple[int, int, int, int]:
    """
    Returns x0, x1, y0, y1, using half-open bounds.
    Accepts either:
      - None
      - (x0, x1, y0, y1)
      - (slice(x0, x1), slice(y0, y1))
    """
    if roi is None:
        return 0, x_size, 0, y_size

    if len(roi) == 2 and all(isinstance(r, slice) for r in roi):
        xs, ys = roi
        x0, x1, xstep = xs.indices(x_size)
        y0, y1, ystep = ys.indices(y_size)

        if xstep != 1 or ystep != 1:
            raise ValueError("ROI slices must have step=1.")

        return x0, x1, y0, y1

    if len(roi) == 4:
        x0, x1, y0, y1 = map(int, roi)
        if x0 < 0:
            x0 += x_size
        if x1 < 0:
            x1 += x_size
        if y0 < 0:
            y0 += y_size
        if y1 < 0:
            y1 += y_size
        return x0, x1, y0, y1

    raise ValueError("roi must be None, (x0, x1, y0, y1), or (x_slice, y_slice).")


def _get_zarr_compressors(src: zarr.Array):
    """
    Zarr v3 uses `compressors`; older arrays may expose only `compressor`.
    """
    if hasattr(src, "compressors"):
        return src.compressors
    return getattr(src, "compressor", None)


def _cast_downscaled_block(block: np.ndarray, out_dtype: np.dtype) -> np.ndarray:
    """
    downscale_local_mean returns means, often floating-point.
    For integer output, round to nearest integer and clip.
    """
    out_dtype = np.dtype(out_dtype)

    if np.issubdtype(out_dtype, np.integer):
        info = np.iinfo(out_dtype)
        block = np.rint(block)
        block = np.clip(block, info.min, info.max)

    return block.astype(out_dtype, copy=False)


def _iter_chunks(n: int, chunk: int) -> Iterable[tuple[int, int]]:
    for start in range(0, n, chunk):
        yield start, min(start + chunk, n)


def _downscale_worker(task: DownscaleTask) -> tuple[int, int, int, int, int]:
    src = zarr.open_array(task.src_path, mode="r")
    dst = zarr.open_array(task.dst_path, mode="r+")

    out_t_len = task.out_t1 - task.out_t0
    out_x_len = task.out_x1 - task.out_x0
    out_y_len = task.out_y1 - task.out_y0

    # Map output block coordinates back to ROI-relative input coordinates.
    # The final block may be smaller than factor * output_size; downscale_local_mean
    # will pad it with cval internally.
    in_x0 = task.roi_x0 + task.out_x0 * task.factor
    in_x1 = min(task.roi_x0 + task.out_x1 * task.factor, task.roi_x1)

    in_y0 = task.roi_y0 + task.out_y0 * task.factor
    in_y1 = min(task.roi_y0 + task.out_y1 * task.factor, task.roi_y1)

    src_ts = task.src_timepoints[task.out_t0 : task.out_t1]

    if len(src_ts) > 0 and src_ts == tuple(range(src_ts[0], src_ts[0] + len(src_ts))):
        block = src[
            task.channel,
            task.src_layer,
            src_ts[0] : src_ts[-1] + 1,
            in_x0:in_x1,
            in_y0:in_y1,
        ]
    else:
        block = np.stack(
            [
                src[
                    task.channel,
                    task.src_layer,
                    int(t),
                    in_x0:in_x1,
                    in_y0:in_y1,
                ]
                for t in src_ts
            ],
            axis=0,
        )

    down = downscale_local_mean(
        block,
        factors=(1, task.factor, task.factor),
        cval=task.cval,
    )

    expected = (out_t_len, out_x_len, out_y_len)
    if down.shape != expected:
        raise RuntimeError(f"Expected downscaled shape {expected}, got {down.shape}.")

    down = _cast_downscaled_block(down, np.dtype(task.out_dtype))

    dst[
        task.channel,
        task.out_layer,
        task.out_t0 : task.out_t1,
        task.out_x0 : task.out_x1,
        task.out_y0 : task.out_y1,
    ] = down

    return (
        task.channel,
        task.out_layer,
        task.out_t0,
        task.out_x0,
        task.out_y0,
    )


def downscale_zarr_local_mean(
    src_zarr_path: str | Path,
    dst_zarr_path: str | Path,
    factor: int,
    *,
    layers: None | slice | range | Sequence[int] | np.ndarray = None,
    timepoints: None | slice | range | Sequence[int] | np.ndarray = None,
    roi: None | tuple[int, int, int, int] | tuple[slice, slice] = None,
    cval: float = 0,
    overwrite: bool = False,
    out_dtype: str | np.dtype | None = None,
    max_workers: int | None = None,
    poll_interval: float = 0.5,
    desc: str = "Downscaling zarr",
) -> zarr.Array:
    """
    Downscale a 5D Zarr array shaped (channel, layer, time, width, height)
    along the last two dimensions using skimage.transform.downscale_local_mean.

    Parameters
    ----------
    src_zarr_path:
        Input Zarr array path.
    dst_zarr_path:
        Output Zarr array path.
    factor:
        Integer downscaling factor applied to width and height.
    layers:
        Optional layer selection. May be None, slice, range, or sequence of ints.
        Output layer axis is compacted to len(layers).
    timepoints:
        Optional time selection. May be None, slice, range, or sequence of ints.
        Output time axis is compacted to len(timepoints).
    roi:
        Optional ROI on width/height. Either:
          - (x0, x1, y0, y1), half-open bounds
          - (slice(x0, x1), slice(y0, y1))
    overwrite:
        Whether to overwrite output Zarr.
    out_dtype:
        Output dtype. Defaults to input dtype. Use e.g. "float32" if you want
        to preserve fractional local means.
    max_workers:
        ProcessPoolExecutor worker count, passed to your progress runner.
    poll_interval:
        Progress polling interval.
    desc:
        tqdm description.

    Returns
    -------
    zarr.Array
        The created and populated output array.
    """
    src_zarr_path = str(src_zarr_path)
    dst_zarr_path = str(dst_zarr_path)

    if factor <= 0:
        raise ValueError("factor must be a positive integer.")

    src = zarr.open_array(src_zarr_path, mode="r")

    if len(src.shape) != 5:
        raise ValueError(
            f"Expected input shape (channel, layer, time, width, height), "
            f"got {src.shape}."
        )

    c, z, t, x, y = map(int, src.shape)
    src_chunks = tuple(map(int, src.chunks))

    layer_idx = _normalize_indices(layers, z, "layer")
    time_idx = _normalize_indices(timepoints, t, "timepoint")

    x0, x1, y0, y1 = _normalize_roi(roi, x, y)

    if not (0 <= x0 < x1 <= x and 0 <= y0 < y1 <= y):
        raise ValueError(f"Invalid ROI {(x0, x1, y0, y1)} for spatial shape {(x, y)}.")

    roi_x = x1 - x0
    roi_y = y1 - y0

    out_x = math.ceil(roi_x / factor)
    out_y = math.ceil(roi_y / factor)

    out_shape = (
        c,
        len(layer_idx),
        len(time_idx),
        out_x,
        out_y,
    )

    if out_dtype is None:
        out_dtype = src.dtype
    out_dtype = np.dtype(out_dtype)

    # Adapt source chunking. For your current chunks
    # (1, 1, 10, width, height), this becomes
    # (1, 1, 10, width/factor, height/factor), bounded by output shape.
    out_chunks = (
        min(src_chunks[0], out_shape[0]),
        min(src_chunks[1], max(out_shape[1], 1)),
        min(src_chunks[2], max(out_shape[2], 1)),
        min(max(1, math.ceil(src_chunks[3] / factor)), max(out_shape[3], 1)),
        min(max(1, math.ceil(src_chunks[4] / factor)), max(out_shape[4], 1)),
    )

    dst = zarr.create_array(
        store=dst_zarr_path,
        shape=out_shape,
        chunks=out_chunks,
        dtype=out_dtype,
        zarr_format=3,
        compressors=_get_zarr_compressors(src),
        fill_value=getattr(src, "fill_value", 0),
        overwrite=overwrite,
        config={"write_empty_chunks": True},
    )

    tasks: list[DownscaleTask] = []

    for ch in range(c):
        for out_layer, src_layer in enumerate(layer_idx):
            for out_t0, out_t1 in _iter_chunks(out_shape[2], out_chunks[2]):
                for out_x0, out_x1 in _iter_chunks(out_shape[3], out_chunks[3]):
                    for out_y0, out_y1 in _iter_chunks(out_shape[4], out_chunks[4]):
                        tasks.append(
                            DownscaleTask(
                                src_path=src_zarr_path,
                                dst_path=dst_zarr_path,
                                factor=int(factor),
                                channel=int(ch),
                                out_layer=int(out_layer),
                                src_layer=int(src_layer),
                                out_t0=int(out_t0),
                                out_t1=int(out_t1),
                                src_timepoints=tuple(map(int, time_idx)),
                                out_x0=int(out_x0),
                                out_x1=int(out_x1),
                                out_y0=int(out_y0),
                                out_y1=int(out_y1),
                                roi_x0=int(x0),
                                roi_x1=int(x1),
                                roi_y0=int(y0),
                                roi_y1=int(y1),
                                out_dtype=str(out_dtype),
                                cval=float(cval),
                            )
                        )

    run_tasks_with_zarr_progress(
        tasks=tasks,
        worker=_downscale_worker,
        zarr_path=dst_zarr_path,
        poll_interval=poll_interval,
        max_workers=max_workers,
        desc=desc,
    )

    return zarr.open_array(dst_zarr_path, mode="r+")
