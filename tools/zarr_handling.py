from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ants
import numpy as np
import zarr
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
