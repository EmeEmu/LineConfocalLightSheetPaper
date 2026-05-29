from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import ants
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm


class DoubleCam_Registration:
    """
    Register paired frames from a dual-camera acquisition.

    This class expects as input a callable ``frameGrabber`` such as the output of
    ``DoubleGrabber.get_minigrabber_t(z)``. That callable must accept a single
    time index ``t`` and return a pair of 2D numpy arrays:

        frameGrabber(t) -> (img_fixed, img_moving)

    The first image is treated as the fixed reference image, and the second
    image is treated as the moving image to be reflected (optionally) and
    registered onto the fixed image.

    Parameters
    ----------
    frameGrabber : Callable[[int], tuple[np.ndarray, np.ndarray]]
        Callable returning a pair of frames for a given time index.
        Typically the output of ``DoubleGrabber.get_minigrabber_t(z)``.
    mirroraxis : int or None, default=1
        Axis used to reflect the moving image before registration and before
        transform application. Set to ``None`` to disable reflection.

    Notes
    -----
    The transform is computed once, from a reference frame, and then reused for
    all subsequent frames. This assumes that the geometric relation between the
    two cameras is constant over time.
    """

    def __init__(
        self,
        frameGrabber: Callable[[int], tuple[np.ndarray, np.ndarray]],
        mirroraxis: int | None = 1,
        transform: None | ants.core.ants_transform.ANTsTransform = None,
    ) -> None:
        self._grabber = frameGrabber
        self._reflect_axis = mirroraxis

        if transform is not None:
            self._transform = transform

    def register_frame(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Register a single frame pair.

        Parameters
        ----------
        i : int
            Time index to load from the frame grabber.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Tuple ``(fixed, moving, moved)`` where:
            - ``fixed`` is the fixed image
            - ``moving`` is the raw moving image before reflection/registration
            - ``moved`` is the registered moving image in fixed-image space

        Notes
        -----
        On the first call, if no transform has been computed yet, this method
        estimates and stores the transform using the current frame pair.
        On later calls, the cached transform is reused.
        """
        fixed, moving = self._load_pair(i)

        if not hasattr(self, "_transform"):
            moved, _ = self._compute_transform(fixed, moving)
        else:
            moved = self._apply(fixed, moving)

        return fixed.numpy(), moving.numpy(), moved.numpy()

    def register_frames(
        self,
        frames_idxs: Iterable[int],
        refframe: int | None = None,
        memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Register a collection of frames using a single cached transform.

        Parameters
        ----------
        frames_idxs : iterable of int
            Time indices to register.
        refframe : int or None, default=None
            Time index used to estimate the registration transform.
            If ``None``, the middle element of ``frames_idxs`` is used.
        memmap : bool, default=False
            If ``True``, allocate the output as a ``numpy.memmap`` instead of an
            in-memory ndarray.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when ``memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            Array of shape ``(2, n_frames, height, width)`` where:
            - ``stack[0]`` contains the fixed images
            - ``stack[1]`` contains the registered moving images

            If ``memmap=True``, the returned object is a ``numpy.memmap``.

        Raises
        ------
        ValueError
            If ``frames_idxs`` is empty, or if ``memmap=True`` and no
            ``memmap_path`` is provided.

        Notes
        -----
        The raw moving images are not stored in the returned stack. Only the
        fixed images and the registered moving images are saved.
        """
        frame_list = [int(t) for t in frames_idxs]
        if len(frame_list) == 0:
            raise ValueError("frames_idxs must contain at least one frame index.")

        if refframe is None:
            refframe = frame_list[len(frame_list) // 2]
        else:
            refframe = int(refframe)

        # Compute and cache the transform using the reference frame.
        fixed_ref, _, moved_ref = self.register_frame(refframe)

        out_dtype = np.result_type(fixed_ref.dtype, moved_ref.dtype)
        stack = self._allocate_output(
            shape=(2, len(frame_list), *fixed_ref.shape),
            dtype=out_dtype,
            memmap=memmap,
            memmap_path=memmap_path,
            memmap_mode=memmap_mode,
        )

        for i, t in enumerate(tqdm(frame_list, desc="Registering frames")):
            fixed, _, moved = self.register_frame(t)
            stack[0, i, :, :] = fixed
            stack[1, i, :, :] = moved

        if isinstance(stack, np.memmap):
            stack.flush()

        return stack

    def correct_transform_from_points(
        self,
        fixed_points,
        moved_points,
        max_match_distance: float | None = None,
    ):
        """
        Correct the current affine transform from manually selected point pairs.

        Parameters
        ----------
        fixed_points : iterable of (x, y)
            Points selected on the fixed image.
        moved_points : iterable of (x, y)
            Corresponding points selected on the currently moved image, i.e. after
            applying the current transform.
        max_match_distance : float or None, default=None
            Optional maximum distance allowed when matching points between the two
            lists. Pairs above this threshold are discarded.

        Returns
        -------
        ants.core.ants_transform.ANTsTransform
            The corrected affine transform.

        Raises
        ------
        RuntimeError
            If no transform has been computed yet.

        Notes
        -----
        Point matching is done automatically by nearest one-to-one assignment, under
        the assumption that the current transform is already reasonably close.

        The point coordinates must be expressed in the same coordinate system as the
        current transform:

        - if ``self._roi is None``, use full-image coordinates
        - if ``self._roi is not None``, use ROI-local coordinates
        """
        if not hasattr(self, "_transform"):
            raise RuntimeError(
                "No transform is stored yet. Compute a registration first."
            )

        self._transform = correct_affine_transform_from_points(
            current_transform=self._transform,
            fixed_points=fixed_points,
            moved_points=moved_points,
            max_match_distance=max_match_distance,
        )
        return self._transform

    def _load_pair(self, i: int) -> tuple[ants.ANTsImage, ants.ANTsImage]:
        """
        Load a frame pair and convert both images to ANTs images.

        Parameters
        ----------
        i : int
            Time index passed to the input frame grabber.

        Returns
        -------
        tuple[ants.ANTsImage, ants.ANTsImage]
            Tuple ``(fixed, moving)`` as ANTs images.
        """
        img1, img2 = self._grabber(i)
        fixed = ants.from_numpy(img1)
        moving = ants.from_numpy(img2)
        return fixed, moving

    def _compute_transform(
        self,
        fixed: ants.ANTsImage,
        moving: ants.ANTsImage,
    ) -> tuple[ants.ANTsImage, str]:
        """
        Estimate and store the registration transform.

        Parameters
        ----------
        fixed : ants.ANTsImage
            Fixed reference image.
        moving : ants.ANTsImage
            Moving image to align to ``fixed``.

        Returns
        -------
        tuple[ants.ANTsImage, str]
            Tuple ``(warped_moving, transform_path)`` where:
            - ``warped_moving`` is the registered moving image
            - ``transform_path`` is the path to the forward transform file

        Notes
        -----
        If ``mirroraxis`` was provided at initialization, reflection is applied
        to the moving image before registration.
        """
        if self._reflect_axis is not None:
            moving = ants.reflect_image(moving, axis=self._reflect_axis)

        print("matching histograms")
        fq1, fq2 = np.quantile(fixed.numpy(), [0.1, 0.9999])
        mq1, mq2 = np.quantile(moving.numpy(), [0.1, 0.9999])
        fixed = ants.from_numpy(np.clip(fixed.numpy(), fq1, fq2))
        moving = ants.from_numpy(np.clip(moving.numpy(), mq1, mq2))
        # moving = ants.ops.histogram_equalize_image(moving)
        # fixed = ants.ops.histogram_equalize_image(fixed)
        # moving = moving.histogram_match_image2(fixed)

        fixed = fixed.histogram_match_image(
            moving,
            number_of_histogram_bins=1000,
            number_of_match_points=128,
            use_threshold_at_mean_intensity=True,
        )

        res = ants.registration(
            fixed,
            moving,
            type_of_transform="AffineFast",
        )
        self._transform = ants.read_transform(res["fwdtransforms"][0])

        return res["warpedmovout"], res["fwdtransforms"][0]

    def _apply(self, fixed: ants.ANTsImage, moving: ants.ANTsImage) -> ants.ANTsImage:
        """
        Apply the cached transform to a moving image.

        Parameters
        ----------
        fixed : ants.ANTsImage
            Fixed reference image defining the output space.
        moving : ants.ANTsImage
            Moving image to transform.

        Returns
        -------
        ants.ANTsImage
            Registered moving image in the fixed-image space.

        Notes
        -----
        If ``mirroraxis`` was provided at initialization, reflection is applied
        before the cached transform is used.
        """
        return apply_ants_transform(
            self._transform,
            fixed,
            moving,
            self._reflect_axis,
        )

    def _allocate_output(
        self,
        shape: tuple[int, ...],
        dtype: np.dtype,
        memmap: bool = False,
        memmap_path: str | Path | None = None,
        memmap_mode: str = "w+",
    ) -> np.ndarray:
        """
        Allocate the output stack as either an ndarray or a memmap.

        Parameters
        ----------
        shape : tuple of int
            Output array shape.
        dtype : np.dtype
            Output dtype.
        memmap : bool, default=False
            Whether to allocate a memory-mapped array.
        memmap_path : str or Path or None, default=None
            Path to the memmap backing file. Required when ``memmap=True``.
        memmap_mode : str, default="w+"
            File mode passed to ``numpy.memmap``.

        Returns
        -------
        np.ndarray
            ``numpy.ndarray`` or ``numpy.memmap`` depending on ``memmap``.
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


def apply_ants_transform(
    transform: ants.core.ants_transform.ANTsTransform,
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    mirroraxis: int | None,
) -> ants.ANTsImage:
    """
    Apply the cached transform to a moving image.

    Parameters
    ----------
    transform : ants.core.ants_transform.ANTsTransform
        2D affine ANTs transform.
    fixed : ants.ANTsImage
        Fixed reference image defining the output space.
    moving : ants.ANTsImage
        Moving image to transform.
    mirroraxis : int or None, default=1
        Axis used to reflect the moving image before registration and before
        transform application. Set to ``None`` to disable reflection.

    Returns
    -------
    ants.ANTsImage
        Registered moving image in the fixed-image space.

    Notes
    -----
    If ``mirroraxis`` was provided at initialization, reflection is applied
    before the cached transform is used.
    """
    if mirroraxis is not None:
        moving = ants.reflect_image(moving, axis=mirroraxis)

    return transform.apply_to_image(moving, fixed)


def correct_affine_transform_from_points(
    current_transform: ants.core.ants_transform.ANTsTransform,
    fixed_points: Iterable[Iterable[float]],
    moved_points: Iterable[Iterable[float]],
    max_match_distance: float | None = None,
    precision: str = "float",
) -> ants.core.ants_transform.ANTsTransform:
    """
    Correct a 2D ANTs affine transform from manually selected point pairs.

    Parameters
    ----------
    current_transform : ants.core.ants_transform.ANTsTransform
        Current 2D affine transform mapping the moving image to the fixed image.
    fixed_points : iterable of (x, y)
        Points selected on the fixed image.
    moved_points : iterable of (x, y)
        Points selected on the currently moved image, i.e. after applying the
        current transform.
    max_match_distance : float or None, default=None
        Optional maximum allowed distance for a matched point pair. Pairs above
        this threshold are discarded.
    precision : str, default="float"
        Precision used to build the returned ANTs transform.

    Returns
    -------
    ants.core.ants_transform.ANTsTransform
        New corrected 2D affine transform.
    """
    fixed = np.asarray(fixed_points, dtype=float)
    moved = np.asarray(moved_points, dtype=float)

    if fixed.ndim != 2 or fixed.shape[1] != 2:
        raise ValueError(f"`fixed_points` must have shape (N, 2), got {fixed.shape}.")
    if moved.ndim != 2 or moved.shape[1] != 2:
        raise ValueError(f"`moved_points` must have shape (M, 2), got {moved.shape}.")
    if len(fixed) == 0 or len(moved) == 0:
        raise ValueError("`fixed_points` and `moved_points` must not be empty.")

    # One-to-one closest matching
    cost = np.linalg.norm(moved[:, None, :] - fixed[None, :, :], axis=2)
    moved_idx, fixed_idx = linear_sum_assignment(cost)
    dists = cost[moved_idx, fixed_idx]

    if max_match_distance is not None:
        keep = dists <= float(max_match_distance)
        moved_idx = moved_idx[keep]
        fixed_idx = fixed_idx[keep]

    if len(moved_idx) < 3:
        raise ValueError(
            "Need at least 3 matched point pairs to estimate a 2D affine transform."
        )

    matched_moved = moved[moved_idx]
    matched_fixed = fixed[fixed_idx]

    def fit_affine_2d_homogeneous(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """
        Fit homogeneous affine matrix H such that dst ~= H @ src.
        """
        X = np.column_stack([src, np.ones(len(src), dtype=float)])
        if np.linalg.matrix_rank(X) < 3:
            raise ValueError("Need at least 3 non-collinear points.")
        B, *_ = np.linalg.lstsq(X, dst, rcond=None)

        H = np.eye(3, dtype=float)
        H[:2, :] = B.T
        return H

    def ants_affine2d_to_homogeneous(
        transform: ants.core.ants_transform.ANTsTransform,
    ) -> np.ndarray:
        """
        Convert ANTs 2D affine transform to homogeneous 3x3 matrix.
        """
        params = np.asarray(transform.parameters, dtype=float).ravel()
        fixed_params = np.asarray(transform.fixed_parameters, dtype=float).ravel()

        if params.size != 6:
            raise ValueError(
                f"Expected 6 parameters for a 2D affine transform, got {params.size}."
            )
        if fixed_params.size != 2:
            raise ValueError(
                f"Expected 2 fixed parameters for a 2D affine transform, got {fixed_params.size}."
            )

        A = params[:4].reshape(2, 2)
        t = params[4:6]
        c = fixed_params

        # ANTs form: y = A(x - c) + c + t = A x + ((I - A)c + t)
        b = (np.eye(2) - A) @ c + t

        H = np.eye(3, dtype=float)
        H[:2, :2] = A
        H[:2, 2] = b
        return H

    def homogeneous_to_ants_affine2d(
        H: np.ndarray,
        precision: str = "float",
    ) -> ants.core.ants_transform.ANTsTransform:
        """
        Convert homogeneous 3x3 affine matrix to ANTs 2D affine transform.
        """
        H = np.asarray(H, dtype=float)
        if H.shape != (3, 3):
            raise ValueError(f"`H` must have shape (3, 3), got {H.shape}.")

        A = H[:2, :2]
        b = H[:2, 2]

        params = np.array(
            [A[0, 0], A[0, 1], A[1, 0], A[1, 1], b[0], b[1]],
            dtype=float,
        )
        fixed_params = np.array([0.0, 0.0], dtype=float)

        return ants.new_ants_transform(
            precision=precision,
            dimension=2,
            transform_type="AffineTransform",
            parameters=params,
            fixed_parameters=fixed_params,
        )

    # Fit correction from moved-space to fixed-space
    H_corr = fit_affine_2d_homogeneous(matched_moved, matched_fixed)

    # Compose with current transform: new = correction ∘ current
    H_current = ants_affine2d_to_homogeneous(current_transform)
    H_new = H_corr @ H_current

    return homogeneous_to_ants_affine2d(H_new, precision=precision)
