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


class ROIExtractor:
    """
    Efficient activity extractor for one (channel, z) plane.

    Parameters
    ----------
    zarrarray : zarr.Array
        Expected shape:
            (channel, z, time, spatial_0, spatial_1)

    rois : sequence of skimage.measure.RegionProperties
        ROIs belonging to this channel/z plane.

    cam : int
        Channel index.

    z : int
        Z-plane index.

    dtype : numpy dtype, default np.float32
        Output/computation dtype.

    verbose : int, default 1
        0 : no progress bars
        1 : extraction progress bars
        2 : preparation + extraction progress bars
    """

    def __init__(
        self,
        zarrarray,
        rois,
        cam,
        z,
        *,
        dtype=np.float32,
        verbose=1,
    ):
        self.zarrarray = zarrarray
        self.rois = rois
        self.cam = int(cam)
        self.z = int(z)
        self.dtype = np.dtype(dtype)
        self.verbose = int(verbose)

        if zarrarray.ndim != 5:
            raise ValueError(
                "Expected zarrarray with dimensions "
                "(channel, z, time, spatial_0, spatial_1)"
            )

        self.n_time = zarrarray.shape[2]
        self.spatial_shape = tuple(zarrarray.shape[-2:])
        self.n_spatial = int(np.prod(self.spatial_shape))

        # Physical Zarr time chunk size.
        self.time_chunk = zarrarray.chunks[2]

        self.labels = np.asarray(
            [roi.label for roi in rois],
            dtype=np.int64,
        )

        self._prepare()

    def _prepare(self):
        """
        Convert all ROI masks to packed flattened pixel indices and
        precompute normalized intensity weights.
        """

        ncols = self.spatial_shape[1]

        indices = []
        weights = []
        sizes = []
        valid_weights = []

        iterator = tqdm(
            self.rois,
            desc="Preparing ROIs",
            unit="ROI",
            disable=self.verbose < 2,
        )

        for roi in iterator:
            # roi.image is the binary ROI mask restricted to its bbox.
            mask = np.asarray(roi.image)

            if mask.ndim != 2:
                raise ValueError("This extractor currently expects 2-D ROIs.")

            # Flattened indices inside the ROI bounding box.
            local_idx = np.flatnonzero(mask)

            bbox_ncols = mask.shape[1]

            rr = local_idx // bbox_ncols
            cc = local_idx % bbox_ncols

            r0 = roi.slice[0].start
            c0 = roi.slice[1].start

            # Global flattened indices into the full spatial image.
            global_idx = ((rr + r0) * ncols + (cc + c0)).astype(np.intp, copy=False)

            indices.append(global_idx)
            sizes.append(global_idx.size)

            # --------------------------------------------------
            # Intensity weights
            # --------------------------------------------------

            intensity = np.asarray(roi.image_intensity)

            w = intensity.ravel()[local_idx].astype(
                self.dtype,
                copy=False,
            )

            # Compute normalization using float64 for robustness.
            wsum = np.sum(w, dtype=np.float64)

            valid = np.all(np.isfinite(w)) and np.isfinite(wsum) and wsum != 0

            if valid:
                w = w / wsum
            else:
                # Prevent NaNs propagating through the packed
                # multiplication. Output will be explicitly NaN.
                w = np.zeros_like(w)

            weights.append(w)
            valid_weights.append(valid)

        self.sizes = np.asarray(sizes, dtype=np.intp)

        self.offsets = np.empty(
            len(self.rois) + 1,
            dtype=np.intp,
        )

        self.offsets[0] = 0
        np.cumsum(self.sizes, out=self.offsets[1:])

        if indices:
            self.pixel_indices = np.concatenate(indices)
            self.weights = np.concatenate(weights)
        else:
            self.pixel_indices = np.empty(0, dtype=np.intp)
            self.weights = np.empty(0, dtype=self.dtype)

        self.valid_weights = np.asarray(
            valid_weights,
            dtype=bool,
        )

        self.n_pixels = self.pixel_indices.size
        self.n_rois = len(self.rois)

    # ==========================================================
    # Time-range handling
    # ==========================================================

    def _normalize_time_range(self, time_range):
        """
        Convert None, slice, or (start, stop) into absolute
        [start, stop) indices.
        """

        if time_range is None:
            return 0, self.n_time

        if isinstance(time_range, slice):
            start, stop, step = time_range.indices(self.n_time)

            if step != 1:
                raise ValueError(
                    "time_range must have step=1. "
                    "Extract a contiguous range and subsample afterward."
                )

            return start, stop

        if len(time_range) != 2:
            raise ValueError(
                "time_range must be None, a slice, " "or a (start, stop) pair."
            )

        start, stop = time_range

        start, stop, step = slice(
            start,
            stop,
        ).indices(self.n_time)

        return start, stop

    def _time_blocks(
        self,
        time_range=None,
        *,
        chunks_per_batch=1,
    ):
        """
        Produce time slices aligned to the physical Zarr chunk
        boundaries whenever possible.
        """

        chunks_per_batch = int(chunks_per_batch)

        if chunks_per_batch < 1:
            raise ValueError("chunks_per_batch must be >= 1")

        start, stop = self._normalize_time_range(time_range)

        if start >= stop:
            return []

        chunk = self.time_chunk

        blocks = []
        t0 = start

        while t0 < stop:
            # Finish on a physical chunk boundary.
            #
            # Example for chunk=10, chunks_per_batch=1:
            #
            #   requested 13:45
            #
            #   13:20
            #   20:30
            #   30:40
            #   40:45
            #
            chunk_index = t0 // chunk

            next_boundary = (chunk_index + chunks_per_batch) * chunk

            t1 = min(
                stop,
                next_boundary,
            )

            blocks.append(slice(t0, t1))
            t0 = t1

        return blocks

    def _get_verbose(self, verbose):
        return self.verbose if verbose is None else int(verbose)

    # ==========================================================
    # Low-level packed iterator
    # ==========================================================

    def _iter_packed_pixels(
        self,
        time_range=None,
        *,
        chunks_per_batch=1,
        verbose=None,
        desc="ROI activity",
    ):
        """
        Yield

            time_slice, packed_pixels

        where packed_pixels has shape

            (n_frames_in_batch, total_number_of_ROI_pixels)

        and pixels belonging to each ROI occupy contiguous columns.
        """

        verbose = self._get_verbose(verbose)

        blocks = self._time_blocks(
            time_range,
            chunks_per_batch=chunks_per_batch,
        )

        iterator = tqdm(
            blocks,
            desc=desc,
            unit="batch",
            disable=verbose < 1,
        )

        for ts in iterator:
            # This is the expensive Zarr operation.
            #
            # Because XY occupies complete Zarr chunks, load the
            # plane ONCE and use it for every ROI.
            block = np.asarray(
                self.zarrarray[
                    self.cam,
                    self.z,
                    ts,
                    :,
                    :,
                ],
                dtype=self.dtype,
            )

            flat = block.reshape(
                block.shape[0],
                -1,
            )

            # One NumPy gather for every ROI simultaneously.
            packed = flat[:, self.pixel_indices]

            yield ts, packed

    # ==========================================================
    # Weighted activity
    # ==========================================================

    def iter_weighted_activity(
        self,
        time_range=None,
        *,
        chunks_per_batch=1,
        verbose=None,
    ):
        """
        Stream intensity-weighted ROI traces one batch at a time.

        Yields
        ------
        time_slice : slice
            Absolute time indices in the original Zarr array.

        activity : ndarray
            Shape:
                (n_rois, n_frames_in_batch)
        """

        for ts, packed in self._iter_packed_pixels(
            time_range,
            chunks_per_batch=chunks_per_batch,
            verbose=verbose,
            desc="Weighted ROI activity",
        ):
            if self.n_rois == 0:
                yield ts, np.empty(
                    (0, packed.shape[0]),
                    dtype=self.dtype,
                )
                continue

            # packed is already a copy produced by advanced
            # indexing, so modify it in-place.
            packed *= self.weights[None, :]

            # Pixel columns are grouped ROI-by-ROI:
            #
            # ROI 0 | ROI 1 | ROI 2 | ...
            #
            # reduceat therefore sums each group without a Python
            # loop over ROIs.
            activity = np.add.reduceat(
                packed,
                self.offsets[:-1],
                axis=1,
            ).T

            activity[~self.valid_weights] = np.nan

            yield ts, activity

    def weighted_activity(
        self,
        time_range=None,
        *,
        chunks_per_batch=1,
        verbose=None,
    ):
        """
        Return the complete intensity-weighted temporal traces.

        Returns
        -------
        ndarray
            Shape:
                (n_rois, n_selected_frames)
        """

        start, stop = self._normalize_time_range(time_range)

        result = np.empty(
            (self.n_rois, stop - start),
            dtype=self.dtype,
        )

        for ts, activity in self.iter_weighted_activity(
            time_range,
            chunks_per_batch=chunks_per_batch,
            verbose=verbose,
        ):
            result[
                :,
                ts.start - start : ts.stop - start,
            ] = activity

        return result

    # ==========================================================
    # Individual pixel activity
    # ==========================================================

    def iter_pixel_activity(
        self,
        time_range=None,
        *,
        chunks_per_batch=1,
        verbose=None,
    ):
        """
        Stream individual ROI pixel traces.

        Yields
        ------
        time_slice : slice

        activity : list of ndarray
            One array per ROI.

            Each array has shape:
                (n_frames_in_batch, n_pixels_in_roi)

            Arrays are views into one packed allocation.
        """

        for ts, packed in self._iter_packed_pixels(
            time_range,
            chunks_per_batch=chunks_per_batch,
            verbose=verbose,
            desc="ROI pixel activity",
        ):
            activity = [
                packed[
                    :,
                    self.offsets[i] : self.offsets[i + 1],
                ]
                for i in range(self.n_rois)
            ]

            yield ts, activity

    def pixel_activity(
        self,
        time_range=None,
        *,
        chunks_per_batch=1,
        verbose=None,
    ):
        """
        Return complete individual-pixel temporal activity.

        Returns
        -------
        list of ndarray
            One array per ROI.

            Each array has shape:
                (n_selected_frames, n_pixels_in_roi)

        Notes
        -----
        The returned arrays are views into one contiguous packed
        allocation.
        """

        start, stop = self._normalize_time_range(time_range)

        packed_result = np.empty(
            (
                stop - start,
                self.n_pixels,
            ),
            dtype=self.dtype,
        )

        for ts, packed in self._iter_packed_pixels(
            time_range,
            chunks_per_batch=chunks_per_batch,
            verbose=verbose,
            desc="ROI pixel activity",
        ):
            packed_result[ts.start - start : ts.stop - start] = packed

        return [
            packed_result[
                :,
                self.offsets[i] : self.offsets[i + 1],
            ]
            for i in range(self.n_rois)
        ]

    # ==========================================================
    # Optional coordinate helper
    # ==========================================================

    def pixel_coords(self, roi_index):
        """
        Return the full-image (row, col) coordinates corresponding
        to the columns returned by pixel_activity() for one ROI.
        """

        idx = self.pixel_indices[self.offsets[roi_index] : self.offsets[roi_index + 1]]

        return np.column_stack(
            np.unravel_index(
                idx,
                self.spatial_shape,
            )
        )


def prepare_rois(
    zarrarray,
    rois,
    cam,
    z,
    *,
    dtype=np.float32,
    verbose=1,
):
    """
    Prepare an ROIExtractor bound to a particular channel/z plane.
    """

    return ROIExtractor(
        zarrarray,
        rois,
        cam,
        z,
        dtype=dtype,
        verbose=verbose,
    )
