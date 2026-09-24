from __future__ import annotations

import napari
import numpy as np
from napari.layers import Image, Shapes
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import generic_filter, percentile_filter


def compute_dff_rolling_percentile(
    fluorescence: ArrayLike,
    window_size: int,
    percentile: float = 8.0,
    *,
    ignore_nan: bool = False,
    edge_mode: str = "reflect",
    eps: float = 1e-12,
    return_baseline: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute ΔF/F using a rolling percentile baseline.

    For each neuron and time point, the baseline F0 is calculated as the
    specified percentile within a centered rolling window:

        dF/F(t) = (F(t) - F0(t)) / F0(t)

    Parameters
    ----------
    fluorescence
        Raw fluorescence with shape (n_neurons, n_timepoints).
    window_size
        Rolling-window width in samples. Must be a positive odd integer.
    percentile
        Percentile used to estimate the baseline. Defaults to 8.
    ignore_nan
        Ignore NaN values when estimating the baseline. NaN-aware filtering
        is slower than regular percentile filtering.
    edge_mode
        How the signal is extended at the recording boundaries. Common
        options are "reflect", "nearest", "mirror", and "wrap".
    eps
        Baseline values with absolute magnitude below this threshold are
        replaced by NaN to prevent unstable division.
    return_baseline
        Return the rolling baseline in addition to ΔF/F.

    Returns
    -------
    dff
        ΔF/F array with shape (n_neurons, n_timepoints).
    baseline
        Rolling baseline with the same shape, returned when
        ``return_baseline=True``.
    """
    fluorescence = np.asarray(fluorescence, dtype=np.float64)

    if fluorescence.ndim != 2:
        raise ValueError("fluorescence must have shape (n_neurons, n_timepoints).")

    if not isinstance(window_size, (int, np.integer)) or window_size <= 0:
        raise ValueError("window_size must be a positive integer.")

    if window_size % 2 == 0:
        raise ValueError(
            "window_size must be odd so that the rolling window is centered."
        )

    if window_size > fluorescence.shape[1]:
        raise ValueError("window_size cannot exceed the number of time points.")

    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100.")

    # Window spans only the time dimension, not the neuron dimension.
    filter_size = (1, window_size)

    if ignore_nan:

        def nan_percentile(values: NDArray[np.float64]) -> float:
            if np.all(np.isnan(values)):
                return np.nan
            return float(np.nanpercentile(values, percentile))

        baseline = generic_filter(
            fluorescence,
            function=nan_percentile,
            size=filter_size,
            mode=edge_mode,
        )
    else:
        baseline = percentile_filter(
            fluorescence,
            percentile=percentile,
            size=filter_size,
            mode=edge_mode,
        )

    # Avoid division by zero or extremely small baseline values.
    baseline = baseline.astype(np.float64, copy=False)
    baseline[np.abs(baseline) < eps] = np.nan

    dff = (fluorescence - baseline) / baseline

    if return_baseline:
        return dff, baseline

    return dff


def add_rectangle_rois_per_layer(
    viewer: napari.Viewer,
    image_layer: Image | str | None = None,
    roi_size: int | tuple[int, int] | None = None,
    layer_name: str = "ROIs",
    edge_color: str = "yellow",
    edge_width: float = 4.0,
) -> Shapes:
    """
    Create a napari Shapes layer containing one rectangle ROI per layer.

    The underlying image data is assumed to have shape ``(n, width, height)``.
    For each plane ``i`` along axis 0, one rectangle is created on the slice
    ``i``. By default, the ROI is a centered square.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer containing the image layer.
    image_layer : napari.layers.Image or str or None, default=None
        Image layer used to infer the base array shape.

        - If an Image layer is given, it is used directly.
        - If a string is given, it is interpreted as the layer name.
        - If None, the function first tries the active selected layer if it is
          an Image, otherwise it uses the first Image layer in the viewer.
    roi_size : int or tuple[int, int] or None, default=None
        Size of the default rectangle ROI.

        - If an int is given, a centered square of side ``roi_size`` is used.
        - If a tuple ``(roi_width, roi_height)`` is given, that rectangle size
          is used.
        - If None, a centered square with side ``min(width, height) // 4`` is
          used.
    layer_name : str, default="ROIs"
        Name of the created Shapes layer.
    edge_color : str, default="yellow"
        Edge color for the rectangle ROIs.
    edge_width : float, default=2.0
        Edge width for the rectangle ROIs.

    Returns
    -------
    napari.layers.Shapes
        The created Shapes layer.

    Raises
    ------
    ValueError
        If no suitable image layer is found, or if its data is not 3D.
    """
    img_layer = _resolve_image_layer(viewer, image_layer)

    shape = tuple(img_layer.data.shape)
    if len(shape) != 3:
        raise ValueError(
            f"Expected image data with shape (n, width, height), got {shape}."
        )

    n, width, height = map(int, shape)

    if roi_size is None:
        side = max(1, min(width, height) // 4)
        roi_w, roi_h = side, side
    elif isinstance(roi_size, int):
        roi_w, roi_h = int(roi_size), int(roi_size)
    else:
        roi_w, roi_h = map(int, roi_size)

    if roi_w <= 0 or roi_h <= 0:
        raise ValueError("ROI size must be strictly positive.")
    if roi_w > width or roi_h > height:
        raise ValueError(
            f"ROI size {(roi_w, roi_h)} does not fit inside image shape "
            f"{(width, height)}."
        )

    x0 = (width - roi_w) / 2.0
    x1 = x0 + roi_w
    y0 = (height - roi_h) / 2.0
    y1 = y0 + roi_h

    rectangles = [
        np.array(
            [
                [i, x0, y0],
                [i, x1, y0],
                [i, x1, y1],
                [i, x0, y1],
            ],
            dtype=float,
        )
        for i in range(n)
    ]

    roi_layer = viewer.add_shapes(
        rectangles,
        shape_type="rectangle",
        name=layer_name,
        edge_color=edge_color,
        edge_width=edge_width,
        face_color="transparent",
        features={"layer_index": np.arange(n, dtype=int)},
    )

    return roi_layer


def rectangle_roi_slices_from_layer(
    shape_layer: Shapes,
) -> list[tuple[int, slice, slice]]:
    """
    Convert a Shapes layer of per-layer rectangle ROIs into slicing indices.

    Each rectangle is assumed to lie on a single plane of a 3D array with shape
    ``(n, width, height)``. The returned list is ordered by layer index and
    contains tuples:

        (layer_index, x_slice, y_slice)

    so that each ROI can be applied as:

        arr[layer_index, x_slice, y_slice]

    Parameters
    ----------
    shape_layer : napari.layers.Shapes
        Shapes layer containing rectangle ROIs.

    Returns
    -------
    list[tuple[int, slice, slice]]
        List of slicing tuples ordered by layer index.

    Notes
    -----
    The slice bounds are computed from the rectangle bounding box using:

    - ``start = floor(min_coord)``
    - ``stop = ceil(max_coord)``

    This makes the result robust to small floating-point coordinate values.
    If a rectangle has been rotated, the returned slices correspond to its
    axis-aligned bounding box.
    """
    rois: list[tuple[int, slice, slice]] = []

    for rect in shape_layer.data:
        rect = np.asarray(rect, dtype=float)

        if rect.ndim != 2 or rect.shape[1] != 3:
            raise ValueError(
                "Expected each shape to have coordinates with shape (4, 3) "
                "for a rectangle on data shaped (n, width, height)."
            )

        layer_idx = int(round(np.mean(rect[:, 0])))

        x_min = int(np.floor(np.min(rect[:, 1])))
        x_max = int(np.ceil(np.max(rect[:, 1])))
        y_min = int(np.floor(np.min(rect[:, 2])))
        y_max = int(np.ceil(np.max(rect[:, 2])))

        rois.append((layer_idx, slice(x_min, x_max), slice(y_min, y_max)))

    rois.sort(key=lambda item: item[0])
    return rois


def _resolve_image_layer(
    viewer: napari.Viewer,
    image_layer: Image | str | None,
) -> Image:
    """
    Resolve an image layer from a napari viewer.
    """
    if isinstance(image_layer, Image):
        return image_layer

    if isinstance(image_layer, str):
        layer = viewer.layers[image_layer]
        if not isinstance(layer, Image):
            raise ValueError(f"Layer '{image_layer}' is not an Image layer.")
        return layer

    active = viewer.layers.selection.active
    if isinstance(active, Image):
        return active

    for layer in viewer.layers:
        if isinstance(layer, Image):
            return layer

    raise ValueError("No Image layer found in the viewer.")


def square_to_condensed(i, j, n):
    """
    Convert square-matrix indices (i, j) to scipy.squareform condensed indices.

    Parameters
    ----------
    i, j : array_like of int
        Row and column indices. Arrays are broadcast together.
        Both (i, j) and (j, i) map to the same condensed index.
    n : int
        Size of the n x n square matrix.

    Returns
    -------
    k : ndarray or scalar
        Condensed-matrix indices.

    Notes
    -----
    Diagonal entries (i == j) have no representation in condensed form.
    """
    i, j = np.broadcast_arrays(
        np.asarray(i, dtype=np.int64),
        np.asarray(j, dtype=np.int64),
    )

    if np.any((i < 0) | (i >= n) | (j < 0) | (j >= n)):
        raise IndexError("Square matrix indices out of bounds.")

    if np.any(i == j):
        raise ValueError("Diagonal entries have no condensed-matrix index.")

    ii = np.minimum(i, j)
    jj = np.maximum(i, j)

    return ii * (2 * n - ii - 1) // 2 + (jj - ii - 1)


def condensed_to_square(k, n):
    """
    Convert scipy.squareform condensed indices to upper-triangle (i, j) indices.

    Parameters
    ----------
    k : array_like of int
        Condensed-matrix indices.
    n : int
        Size of the corresponding n x n square matrix.

    Returns
    -------
    i, j : ndarray or scalar
        Square-matrix indices, always with i < j.
    """
    k = np.asarray(k, dtype=np.int64)

    m = n * (n - 1) // 2
    if np.any((k < 0) | (k >= m)):
        raise IndexError("Condensed matrix index out of bounds.")

    row_start = np.arange(n - 1, dtype=np.int64)
    row_start = row_start * (2 * n - row_start - 1) // 2

    i = np.searchsorted(row_start, k, side="right") - 1
    j = i + 1 + (k - row_start[i])

    return i, j
