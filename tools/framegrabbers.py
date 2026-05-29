"""
FrameGrabbers.py

Utilities for reading image sequences as z/t hyperstacks.

This module defines a common abstract base class, ``FrameGrabber``, and two
concrete implementations:

- ``DcimgFrameGrabber`` for Hamamatsu DCIMG files
- ``TiffFrameGrabber`` for directories of TIFF files

Both grabbers expose the same interface for loading:
- a frame by linear index
- a frame by (z, t) coordinates
- a full z-layer across time
- a full time cycle across z

Stack ordering
--------------
Frames are assumed to be arranged as:

    t0z0, t0z1, ..., t0zN, t1z0, t1z1, ..., t1zN, ...

so that the logical frame index is:

    idx = t * nLayers + z

Important note about idx_offset
-------------------------------
``idx_offset`` is a retrieval-time offset used to align multiple recordings.

It does NOT:
- skip frames during initialization
- change ``nFrames``
- change ``nCycles``
- crop the hyperstack to the overlapping range

Instead, it only changes which source frame is returned when a logical frame is
requested:

    source_idx = logical_idx + idx_offset

This means:
- positive offsets shift retrieval forward in the source
- negative offsets shift retrieval backward in the source
- some logical frame requests may become invalid near the boundaries and raise
  ``IndexError``
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

import numpy as np
import tifffile
from dcimg import DCIMGFile
from tqdm import tqdm


class FrameGrabber(ABC):
    """
    Abstract base class for z/t frame grabbers.

    Child classes must implement ``_load_source_frame()``, which loads a single
    2D frame from a source-specific physical frame index.

    Parameters
    ----------
    nLayers : int, default=25
        Number of z-planes per time cycle.
    idx_offset : int, default=0
        Retrieval-time frame offset used to align multiple recordings.
    mirroraxis : int or None, default=1
        Axis used to reflect images. Set to ``None`` to disable reflection.

    Attributes
    ----------
    nLayers : int
        Number of z-planes per cycle.
    nCycles : int
        Number of time cycles in the logical stack.
    imsize : tuple[int, int]
        Image shape as (height, width).
    dtype : np.dtype
        Numpy dtype of the image frames.
    """

    def __init__(
        self,
        nLayers: int = 25,
        idx_offset: int = 0,
        mirroraxis: int | None = None,
    ) -> None:
        if nLayers <= 0:
            raise ValueError("nLayers must be a positive integer.")

        self.nLayers = int(nLayers)
        self._offset = int(idx_offset)
        self._reflect_axis = mirroraxis

        self._fNumber = 0
        self.nCycles = 0
        self.imsize: tuple[int, int] | None = None
        self.dtype: np.dtype | None = None

    @property
    def nFrames(self) -> int:
        """
        Total number of frames in the logical stack.

        This is derived from the underlying source and is NOT modified by
        ``idx_offset``.
        """
        return self._fNumber

    @abstractmethod
    def _load_source_frame(self, source_idx: int) -> np.ndarray:
        """
        Load a single frame from the underlying source.

        Parameters
        ----------
        source_idx : int
            Physical frame index in the source data.

        Returns
        -------
        np.ndarray
            2D image frame.
        """
        raise NotImplementedError

    def load_img_by_idx(self, idx: int) -> np.ndarray:
        """
        Load a single frame by logical frame index.

        The logical index is first mapped to a source index via:

            source_idx = idx + idx_offset

        Parameters
        ----------
        idx : int
            Zero-based logical frame index.

        Returns
        -------
        np.ndarray
            2D image frame.

        Raises
        ------
        IndexError
            If the aligned source frame lies outside the available range.
        """
        self._validate_logical_idx(idx)
        source_idx = idx + self._offset
        self._validate_source_idx(source_idx)
        return self._load_source_frame(source_idx)

    def load_img_by_zt(self, z: int, t: int) -> np.ndarray:
        """
        Load a single frame by z-layer and time-cycle coordinates.
        """
        return self.load_img_by_idx(self._get_idx_from_zt(z, t))

    def load_layer(
        self,
        z: int,
        cycles: Iterable[int] | None = None,
        use_memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Load one z-layer across a selected set of time cycles.

        Parameters
        ----------
        z : int
            Zero-based z-layer index.
        cycles : iterable of int or None, default=None
            Time-cycle indices to load. If ``None``, all cycles are loaded.
            The returned array preserves the order of the provided iterable.
        use_memmap : bool, default=False
            If ``True``, allocate the output as a ``numpy.memmap`` instead of an
            in-memory ndarray.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when
            ``use_memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(cycles), height, width)``. If
            ``use_memmap=True``, the returned object is a ``numpy.memmap``.
        """
        self._validate_z(z)
        self._validate_initialized()

        cycle_idxs = self._normalize_indices(
            indices=cycles,
            upper_bound=self.nCycles,
            name="cycles",
        )

        stack = self._allocate_stack(
            shape=(len(cycle_idxs), *self.imsize),
            use_memmap=use_memmap,
            memmap_path=memmap_path,
            memmap_mode=memmap_mode,
        )

        for i, t in enumerate(tqdm(cycle_idxs, desc=f"Loading layer z={z}")):
            stack[i, :, :] = self.load_img_by_zt(z, t)

        if isinstance(stack, np.memmap):
            stack.flush()

        return stack

    def load_cycle(
        self,
        t: int,
        z_layers: Iterable[int] | None = None,
        use_memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Load one time cycle across a selected set of z-layers.

        Parameters
        ----------
        t : int
            Zero-based time-cycle index.
        z_layers : iterable of int or None, default=None
            Z-layer indices to load. If ``None``, all z-layers are loaded.
            The returned array preserves the order of the provided iterable.
        use_memmap : bool, default=False
            If ``True``, allocate the output as a ``numpy.memmap`` instead of an
            in-memory ndarray.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when
            ``use_memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(z_layers), height, width)``. If
            ``use_memmap=True``, the returned object is a ``numpy.memmap``.
        """
        self._validate_t(t)
        self._validate_initialized()

        z_idxs = self._normalize_indices(
            indices=z_layers,
            upper_bound=self.nLayers,
            name="z_layers",
        )

        stack = self._allocate_stack(
            shape=(len(z_idxs), *self.imsize),
            use_memmap=use_memmap,
            memmap_path=memmap_path,
            memmap_mode=memmap_mode,
        )

        for i, z in enumerate(tqdm(z_idxs, desc=f"Loading cycle t={t}")):
            stack[i, :, :] = self.load_img_by_zt(z, t)

        if isinstance(stack, np.memmap):
            stack.flush()

        return stack

    def get_minigrabber_t(self, z: int) -> Callable[[int], np.ndarray]:
        """
        Return a lightweight function that only varies over time for a fixed z.
        """
        self._validate_z(z)
        return lambda t: self.load_img_by_zt(z, t)

    def _get_idx_from_zt(self, z: int, t: int) -> int:
        """
        Convert ``(z, t)`` coordinates to a logical frame index.
        """
        self._validate_z(z)
        self._validate_t(t)
        return t * self.nLayers + z

    def _set_stack_geometry(
        self,
        n_frames: int,
        imsize: tuple[int, int],
        dtype: np.dtype,
    ) -> None:
        """
        Initialize stack geometry and metadata.
        """
        if n_frames <= 0:
            raise ValueError("No frames were found in the source.")
        if n_frames % self.nLayers != 0:
            raise ValueError(
                f"Number of frames ({n_frames}) is not divisible by "
                f"nLayers ({self.nLayers})."
            )

        self._fNumber = int(n_frames)
        self.nCycles = self._fNumber // self.nLayers
        self.imsize = (int(imsize[0]), int(imsize[1]))
        self.dtype = np.dtype(dtype)

    def _normalize_indices(
        self,
        indices: Iterable[int] | None,
        upper_bound: int,
        name: str,
    ) -> list[int]:
        """
        Normalize an optional iterable of indices.

        Parameters
        ----------
        indices : iterable of int or None
            Indices provided by the user. If ``None``, the full valid range is
            returned.
        upper_bound : int
            Exclusive upper bound for valid indices.
        name : str
            Name of the index collection, used in error messages.

        Returns
        -------
        list[int]
            Validated indices in the same order as provided by the user.
        """
        if indices is None:
            return list(range(upper_bound))

        out = [int(i) for i in indices]
        for i in out:
            if not 0 <= i < upper_bound:
                raise IndexError(
                    f"{name} contains index {i}, which is out of bounds for "
                    f"range [0, {upper_bound})."
                )
        return out

    def _allocate_stack(
        self,
        shape: tuple[int, ...],
        use_memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Allocate an output array, either in memory or as a numpy memmap.

        Parameters
        ----------
        shape : tuple of int
            Output shape.
        use_memmap : bool, default=False
            Whether to allocate a memmap.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when
            ``use_memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            ``numpy.ndarray`` or ``numpy.memmap`` depending on
            ``use_memmap``.
        """
        self._validate_initialized()

        if not use_memmap:
            return np.empty(shape, dtype=self.dtype)

        if memmap_path is None:
            raise ValueError("memmap_path must be provided when use_memmap=True.")

        return np.memmap(
            filename=Path(memmap_path),
            dtype=self.dtype,
            mode=memmap_mode,
            shape=shape,
        )

    def _validate_initialized(self) -> None:
        """Ensure that stack metadata has been initialized."""
        if self.imsize is None or self.dtype is None:
            raise RuntimeError("FrameGrabber metadata has not been initialized.")

    def _validate_logical_idx(self, idx: int) -> None:
        """Validate a logical frame index."""
        if not 0 <= idx < self._fNumber:
            raise IndexError(
                f"Logical frame index {idx} is out of bounds for "
                f"{self._fNumber} frames."
            )

    def _validate_source_idx(self, source_idx: int) -> None:
        """Validate a source frame index after applying alignment offset."""
        if not 0 <= source_idx < self._fNumber:
            raise IndexError(
                f"Aligned source frame index {source_idx} is out of bounds for "
                f"{self._fNumber} source frames (idx_offset={self._offset})."
            )

    def _validate_z(self, z: int) -> None:
        """Validate a z-layer index."""
        if not 0 <= z < self.nLayers:
            raise IndexError(f"z index {z} is out of bounds for {self.nLayers} layers.")

    def _validate_t(self, t: int) -> None:
        """Validate a time-cycle index."""
        if not 0 <= t < self.nCycles:
            raise IndexError(f"t index {t} is out of bounds for {self.nCycles} cycles.")


class DcimgFrameGrabber(FrameGrabber):
    """
    Frame grabber for a single DCIMG file.

    Parameters
    ----------
    inpath : str or Path
        Path to the DCIMG file.
    nLayers : int, default=25
        Number of z-planes per time cycle.
    fileext : str, default=".dcimg"
        Expected file extension. Stored for bookkeeping.
    idx_offset : int, default=0
        Retrieval-time frame offset used for alignment with another recording.
    mirroraxis : int or None, default=1
        Axis used to reflect images. Set to ``None`` to disable reflection.
    """

    def __init__(
        self,
        inpath: str | Path,
        nLayers: int = 25,
        fileext: str = ".dcimg",
        idx_offset: int = 0,
        mirroraxis: int | None = None,
    ) -> None:
        super().__init__(nLayers=nLayers, idx_offset=idx_offset, mirroraxis=mirroraxis)

        self._inpath = Path(inpath)
        self._fileext = fileext

        if not self._inpath.exists():
            raise FileNotFoundError(f"DCIMG file not found: {self._inpath}")

        self._f = DCIMGFile(self._inpath)

        total_frames = int(self._f.zsize)
        sample = self._f[0, :, :]
        if sample.ndim != 2:
            raise ValueError(
                f"Expected 2D frames, got shape {sample.shape} from {self._inpath}."
            )

        self._set_stack_geometry(
            n_frames=total_frames,
            imsize=(int(self._f.ysize), int(self._f.xsize)),
            dtype=sample.dtype,
        )

    def _load_source_frame(self, source_idx: int) -> np.ndarray:
        """
        Load a frame from the DCIMG file by physical source index.

        Parameters
        ----------
        source_idx : int
            Physical frame index in the DCIMG file.

        Returns
        -------
        np.ndarray
            2D image frame.
        """
        if self._reflect_axis is None:
            return self._f[source_idx, :, :]
        elif self._reflect_axis == 0:
            return self._f[source_idx, ::-1, :]
        elif self._reflect_axis == 1:
            return self._f[source_idx, :, ::-1]


class TiffFrameGrabber(FrameGrabber):
    """
    Frame grabber for a directory of TIFF files.

    Parameters
    ----------
    indir : str or Path
        Directory containing TIFF frames.
    nLayers : int, default=25
        Number of z-planes per time cycle.
    fileext : str, default=".tif"
        File extension used to discover TIFF files.
    idx_offset : int, default=0
        Retrieval-time frame offset used for alignment with another recording.

    Notes
    -----
    This implementation is aligned with ``DcimgFrameGrabber``:
    TIFF files are treated as a linear frame sequence, and ``idx_offset`` is
    only applied when loading a frame.
    """

    def __init__(
        self,
        indir: str | Path,
        nLayers: int = 25,
        fileext: str = ".tif",
        idx_offset: int = 0,
    ) -> None:
        super().__init__(nLayers=nLayers, idx_offset=idx_offset)

        self._indir = Path(indir)
        self._fileext = fileext

        if not self._indir.exists():
            raise FileNotFoundError(f"Input directory not found: {self._indir}")
        if not self._indir.is_dir():
            raise NotADirectoryError(f"Expected a directory: {self._indir}")

        self._files = sorted(self._indir.glob(f"*{self._fileext}"))
        if not self._files:
            raise FileNotFoundError(
                f"No files matching '*{self._fileext}' found in {self._indir}."
            )

        sample = tifffile.imread(self._files[0])
        if sample.ndim != 2:
            raise ValueError(
                f"Expected 2D TIFF frames, got shape {sample.shape} "
                f"from {self._files[0]}."
            )

        self._set_stack_geometry(
            n_frames=len(self._files),
            imsize=sample.shape,
            dtype=sample.dtype,
        )

    def _load_source_frame(self, source_idx: int) -> np.ndarray:
        """
        Load a frame from the TIFF sequence by physical source index.

        Parameters
        ----------
        source_idx : int
            Physical frame index in the sorted TIFF list.

        Returns
        -------
        np.ndarray
            2D image frame.
        """
        return tifffile.imread(self._files[source_idx])


class DoubleGrabber:
    """
    Convenience wrapper for two synchronized frame grabbers.

    Parameters
    ----------
    grabber1 : FrameGrabber
        First frame grabber.
    grabber2 : FrameGrabber
        Second frame grabber.

    Notes
    -----
    This class assumes both grabbers share the same logical stack geometry.
    Their internal ``idx_offset`` values may differ.
    """

    def __init__(self, grabber1: FrameGrabber, grabber2: FrameGrabber) -> None:
        self.grabber1 = grabber1
        self.grabber2 = grabber2

        if self.grabber1.nLayers != self.grabber2.nLayers:
            raise ValueError("grabber1 and grabber2 must have the same nLayers.")
        if self.grabber1.nCycles != self.grabber2.nCycles:
            raise ValueError("grabber1 and grabber2 must have the same nCycles.")

        self.nLayers = self.grabber1.nLayers
        self.nCycles = self.grabber1.nCycles

    def load_img_by_zt(self, z: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Load paired frames from both grabbers at the same logical ``(z, t)``.

        Parameters
        ----------
        z : int
            Zero-based z-layer index.
        t : int
            Zero-based time-cycle index.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Pair of 2D image frames.
        """
        return (
            self.grabber1.load_img_by_zt(z, t),
            self.grabber2.load_img_by_zt(z, t),
        )

    def load_layer(
        self,
        z: int,
        cycles: Iterable[int] | None = None,
        use_memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Load both z-layer across a selected set of time cycles.

        Parameters
        ----------
        z : int
            Zero-based z-layer index.
        cycles : iterable of int or None, default=None
            Time-cycle indices to load. If ``None``, all cycles are loaded.
            The returned array preserves the order of the provided iterable.
        use_memmap : bool, default=False
            If ``True``, allocate the output as a ``numpy.memmap`` instead of an
            in-memory ndarray.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when
            ``use_memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(cycles), height, width)``. If
            ``use_memmap=True``, the returned object is a ``numpy.memmap``.
        np.ndarray
            Array of shape ``(len(cycles), height, width)``. If
            ``use_memmap=True``, the returned object is a ``numpy.memmap``.
        """
        return (
            self.grabber1.load_layer(
                z,
                cycles,
                use_memmap,
                memmap_path,
                memmap_mode,
            ),
            self.grabber2.load_layer(
                z,
                cycles,
                use_memmap,
                memmap_path,
                memmap_mode,
            ),
        )

    def load_cycle(
        self,
        t: int,
        z_layers: Iterable[int] | None = None,
        use_memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Load both time cycle across a selected set of z-layers.

        Parameters
        ----------
        t : int
            Zero-based time-cycle index.
        z_layers : iterable of int or None, default=None
            Z-layer indices to load. If ``None``, all z-layers are loaded.
            The returned array preserves the order of the provided iterable.
        use_memmap : bool, default=False
            If ``True``, allocate the output as a ``numpy.memmap`` instead of an
            in-memory ndarray.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when
            ``use_memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(z_layers), height, width)``. If
            ``use_memmap=True``, the returned object is a ``numpy.memmap``.
        np.ndarray
            Array of shape ``(len(z_layers), height, width)``. If
            ``use_memmap=True``, the returned object is a ``numpy.memmap``.
        """
        return (
            self.grabber1.load_cycle(
                t,
                z_layers,
                use_memmap,
                memmap_path,
                memmap_mode,
            ),
            self.grabber2.load_cycle(
                t,
                z_layers,
                use_memmap,
                memmap_path,
                memmap_mode,
            ),
        )

    def get_minigrabber_t(
        self,
        z: int,
    ) -> Callable[[int], tuple[np.ndarray, np.ndarray]]:
        """
        Return a lightweight function that loads paired frames over time.

        Parameters
        ----------
        z : int
            Zero-based z-layer index.

        Returns
        -------
        Callable[[int], tuple[np.ndarray, np.ndarray]]
            Function such that ``f(t)`` returns the two paired frames.
        """
        return lambda t: self.load_img_by_zt(z, t)
