import numpy as np
from scipy import ndimage as ndi


def _to_gray_float(image, normalize=True, pad=0):
    img = np.asarray(image)
    img = np.pad(img, pad)

    if img.ndim == 3:
        # Simple RGB/RGBA -> grayscale conversion.
        img = img[..., :3].astype(float).mean(axis=2)
    else:
        img = img.astype(float)

    if normalize:
        mn, mx = np.nanmin(img), np.nanmax(img)
        if mx > mn:
            img = (img - mn) / (mx - mn)

    return img


def _rectangle_polygon(width, height, n, margin=1.0):
    """
    Create N points equally spaced around the image border.
    Coordinates are returned as (x, y).
    """
    corners = np.array(
        [
            [margin, margin],
            [width - 1 - margin, margin],
            [width - 1 - margin, height - 1 - margin],
            [margin, height - 1 - margin],
        ],
        dtype=float,
    )

    closed = np.vstack([corners, corners[0]])
    segments = closed[1:] - closed[:-1]
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]

    total_length = cumulative[-1]
    distances = np.linspace(0, total_length, n, endpoint=False)

    points = []
    for d in distances:
        j = np.searchsorted(cumulative, d, side="right") - 1
        j = min(j, len(lengths) - 1)
        t = (d - cumulative[j]) / lengths[j]
        points.append(closed[j] + t * segments[j])

    return np.asarray(points)


def _sample_segment(p0, p1, spacing=1.0):
    """
    Sample points along a segment from p0 to p1.
    p0 and p1 are in (x, y) coordinates.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)

    length = np.linalg.norm(p1 - p0)
    n_samples = max(2, int(np.ceil(length / spacing)) + 1)

    t = np.linspace(0.0, 1.0, n_samples)
    return (1.0 - t)[:, None] * p0 + t[:, None] * p1


def _sample_polygon_edges(vertices, spacing=1.0):
    vertices = np.asarray(vertices, dtype=float)

    samples = []
    n = len(vertices)

    for i in range(n):
        seg = _sample_segment(vertices[i], vertices[(i + 1) % n], spacing)

        # Avoid repeated samples at shared vertices.
        if i > 0:
            seg = seg[1:]

        samples.append(seg)

    return np.vstack(samples)


def _values_at_xy(image, xy):
    """
    Bilinear interpolation of image at points xy.

    xy is in (x, y) coordinates.
    scipy.ndimage.map_coordinates expects (row, col) = (y, x).
    """
    coords = np.vstack([xy[:, 1], xy[:, 0]])
    return ndi.map_coordinates(image, coords, order=1, mode="nearest")


def _points_in_bounds(xy, width, height):
    return (
        np.all(xy[:, 0] >= 0)
        and np.all(xy[:, 0] <= width - 1)
        and np.all(xy[:, 1] >= 0)
        and np.all(xy[:, 1] <= height - 1)
    )


def polygon_is_valid(vertices, averaged_image, thresh, spacing=1.0):
    """
    A polygon is valid if all sampled points along all segments have
    averaged image value <= thresh.
    """
    h, w = averaged_image.shape
    vertices = np.asarray(vertices, dtype=float)

    if not _points_in_bounds(vertices, w, h):
        return False

    edge_points = _sample_polygon_edges(vertices, spacing=spacing)

    if not _points_in_bounds(edge_points, w, h):
        return False

    vals = _values_at_xy(averaged_image, edge_points)
    return bool(np.all(vals <= thresh))


def _local_edges_valid(vertices, i, averaged_image, thresh, spacing=1.0):
    """
    Check only the two edges connected to vertex i.
    This is faster than checking the whole polygon after moving one node.
    """
    h, w = averaged_image.shape
    vertices = np.asarray(vertices, dtype=float)
    n = len(vertices)

    pts = np.vstack(
        [
            _sample_segment(vertices[(i - 1) % n], vertices[i], spacing),
            _sample_segment(vertices[i], vertices[(i + 1) % n], spacing),
        ]
    )

    if not _points_in_bounds(pts, w, h):
        return False

    vals = _values_at_xy(averaged_image, pts)
    return bool(np.all(vals <= thresh))


def _normalize_rows(a):
    a = np.asarray(a, dtype=float)
    lengths = np.linalg.norm(a, axis=1)

    out = a.copy()
    good = lengths > 1e-12

    out[good] /= lengths[good, None]
    out[~good] = 0.0

    return out


def inward_vertex_normals(vertices):
    """
    Estimate inward direction at each vertex.

    The sign of each normal is chosen so that it points approximately
    toward the polygon centroid.
    """
    v = np.asarray(vertices, dtype=float)

    e_prev = v - np.roll(v, 1, axis=0)
    e_next = np.roll(v, -1, axis=0) - v

    n_prev = _normalize_rows(np.c_[-e_prev[:, 1], e_prev[:, 0]])
    n_next = _normalize_rows(np.c_[-e_next[:, 1], e_next[:, 0]])

    normals = _normalize_rows(n_prev + n_next)

    centroid = v.mean(axis=0)
    to_centroid = _normalize_rows(centroid - v)

    flip = np.sum(normals * to_centroid, axis=1) < 0
    normals[flip] *= -1

    bad = np.linalg.norm(normals, axis=1) < 1e-12
    normals[bad] = to_centroid[bad]

    return normals


def smooth_polygon(vertices, smooth):
    """
    Cyclic Laplacian smoothing.

    smooth = 0 means no smoothing.
    smooth = 1 replaces each point by the average of its two neighbors.

    Recommended values: 0.05 to 0.4.
    """
    if not (0 <= smooth <= 1):
        raise ValueError("smooth should be in [0, 1].")

    v = np.asarray(vertices, dtype=float)

    if smooth == 0:
        return v.copy()

    neighbor_average = 0.5 * (np.roll(v, 1, axis=0) + np.roll(v, -1, axis=0))

    return (1.0 - smooth) * v + smooth * neighbor_average


def shrink_wrap_contour(
    image,
    N=50,
    thresh=200,
    kernel=20,
    smooth=0.90,
    step=1.0,
    max_iterations=500,
    tol=0.1,
    segment_spacing=1.0,
    init_margin=1.0,
    normalize=False,
    verbose=False,
):
    """
    Shrink a polygon from the image edge until it reaches a bright object.

    Parameters
    ----------
    image : array
        Input image, grayscale or RGB.
    N : int
        Number of polygon nodes.
    thresh : float
        Object threshold. The forbidden region is averaged_image > thresh.
        If normalize=True, this should usually be in [0, 1].
    kernel : int
        Spatial averaging kernel size in pixels.
    smooth : float
        Polygon smoothing strength, in [0, 1].
    step : float
        Shrink step per iteration, in pixels.
    max_iterations : int
        Maximum number of iterations.
    tol : float
        Stop when the maximum node displacement between iterations is < tol.
    segment_spacing : float
        Sampling distance along polygon edges, in pixels.
        Smaller is safer but slower.
    init_margin : float
        Initial distance from the image border.
    normalize : bool
        If True, image is normalized to [0, 1].
    verbose : bool
        Print iteration diagnostics.

    Returns
    -------
    vertices : ndarray, shape (N, 2)
        Final polygon vertices in (x, y) coordinates.
    averaged_image : ndarray
        Kernel-averaged image used for threshold testing.
    history : list of dict
        Iteration diagnostics.
    """

    img = _to_gray_float(image, normalize=normalize, pad=int(kernel))
    h, w = img.shape

    if kernel is not None and kernel > 1:
        averaged_image = ndi.uniform_filter(img, size=int(kernel), mode="nearest")
    else:
        averaged_image = img.copy()

    vertices = _rectangle_polygon(w, h, N, margin=init_margin)

    if not polygon_is_valid(vertices, averaged_image, thresh, spacing=segment_spacing):
        raise ValueError(
            "Initial border polygon is invalid: it intersects pixels above "
            "threshold. Try a higher thresh, smaller init_margin, or padding "
            "the image."
        )

    history = []

    for iteration in range(max_iterations):
        previous = vertices.copy()
        normals = inward_vertex_normals(vertices)

        moved_nodes = 0

        # Move each node inward, but only if its two adjacent segments remain valid.
        for i in range(N):
            proposal = vertices.copy()
            proposal[i] = vertices[i] + step * normals[i]

            if _local_edges_valid(
                proposal, i, averaged_image, thresh, spacing=segment_spacing
            ):
                vertices = proposal
                moved_nodes += 1

        # Smooth the polygon, but backtrack if smoothing would cross the object.
        if smooth > 0:
            smoothed = smooth_polygon(vertices, smooth)

            for alpha in (1.0, 0.75, 0.5, 0.25, 0.10, 0.05):
                candidate = (1.0 - alpha) * vertices + alpha * smoothed

                if polygon_is_valid(
                    candidate, averaged_image, thresh, spacing=segment_spacing
                ):
                    vertices = candidate
                    break

        displacement = np.linalg.norm(vertices - previous, axis=1)
        max_disp = float(displacement.max())
        mean_disp = float(displacement.mean())

        history.append(
            {
                "iteration": iteration,
                "moved_nodes": moved_nodes,
                "mean_displacement": mean_disp,
                "max_displacement": max_disp,
            }
        )

        if verbose and (iteration % 25 == 0 or max_disp < tol):
            print(
                f"{iteration:4d}: "
                f"moved={moved_nodes:4d}, "
                f"mean_disp={mean_disp:.4g}, "
                f"max_disp={max_disp:.4g}"
            )

        if max_disp < tol:
            break

    return vertices - kernel, averaged_image, history
