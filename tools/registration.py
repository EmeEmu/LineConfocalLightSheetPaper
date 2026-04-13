from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import ants
import numpy as np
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
