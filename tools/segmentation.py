from multiprocessing import Pool

import numpy as np
from scipy.signal import order_filter
from scipy.spatial import KDTree
from skimage.filters import gaussian, rank
from skimage.measure import label, regionprops
from skimage.morphology import disk, local_minima
from skimage.segmentation import watershed
from tqdm import tqdm

from .zarr_handling import prepare_rois


def rescaled(greystack: np.ndarray, frac: float):
    """Adapated from Antoine Hubert."""
    npixel = greystack.size
    S = greystack.reshape(1, npixel)
    min_percentile = np.maximum(int(npixel * frac), 1)
    max_percentile = npixel - min_percentile
    S = np.sort(S)
    return (greystack - S[0, min_percentile]) / (
        S[0, max_percentile] - S[0, min_percentile]
    )


def complement(greystack: np.ndarray):
    """Adapated from Antoine Hubert."""
    return np.ones_like(greystack) - greystack


def gaussian_filtering(greystack: np.ndarray, sigma: int, normalize=True):
    """Adapated from Antoine Hubert."""
    # u = cv2.getGaussianKernel(k, 1)
    # kernel = np.outer(u, u)
    # smothed = convolve(greystack, kernel, mode="same")
    smothed = gaussian(greystack, sigma=sigma, preserve_range=not normalize)
    if normalize:
        return smothed / smothed.max()
    else:
        return smothed


def order_filtering(
    greystack: np.ndarray,
    scale_count: int,
    min_frac: float,
    max_frac: float,
    epsilon=1.0e-16,
):
    """Adapted from Antoine Hubert."""
    min_val = int((scale_count**2) * min_frac)
    max_val = int((scale_count**2) * max_frac)
    domain = np.ones([scale_count, scale_count])

    B = order_filter(greystack, domain, min_val)
    C = order_filter(greystack, domain, max_val)

    imReZero = greystack - B
    imReZero[imReZero < 0] = 0

    imRange = C - B
    imRange[imRange < epsilon] = epsilon

    imNorm = rescaled(imReZero / imRange, 0.05)
    imNorm[imNorm < 0] = 0
    imNorm[imNorm > 1] = 1
    return imNorm


def thresholding(greystack: np.ndarray, thres: float):
    """Adapted from Antoine Hubert."""
    binary = np.zeros_like(greystack, dtype=np.int8)
    binary[greystack > thres] = 1
    binary[greystack <= thres] = 0
    return binary


def reconstruct_labels_from_regionprops(original_labels, regions):
    reconstructed = np.zeros_like(original_labels)
    k = 0
    for r in regions:
        reconstructed[r.slice][r.image] = k
        k += 1
    return reconstructed


def construct_propertymap_from_regionprops(original_labels, regions, properti):
    constructed = np.zeros_like(original_labels, dtype=np.float64)
    for i, r in enumerate(regions):
        if isinstance(properti, str):
            constructed[r.slice][r.image] = getattr(r, properti)
        else:
            constructed[r.slice][r.image] = properti[i]
    return constructed


def intensity_weighted_overlap(
    region1, intensity1, region2, intensity2, normalize=True
):
    r1_min, c1_min, r1_max, c1_max = region1.bbox
    r2_min, c2_min, r2_max, c2_max = region2.bbox

    # Quick rejection if bboxes do not overlap
    if r1_max <= r2_min or r2_max <= r1_min or c1_max <= c2_min or c2_max <= c1_min:
        return 0.0

    # Combined bounding box
    r_min = min(r1_min, r2_min)
    c_min = min(c1_min, c2_min)
    r_max = max(r1_max, r2_max)
    c_max = max(c1_max, c2_max)

    shape = (r_max - r_min, c_max - c_min)

    A = np.zeros(shape, dtype=float)
    B = np.zeros(shape, dtype=float)

    s1 = (
        slice(r1_min - r_min, r1_max - r_min),
        slice(c1_min - c_min, c1_max - c_min),
    )

    s2 = (
        slice(r2_min - r_min, r2_max - r_min),
        slice(c2_min - c_min, c2_max - c_min),
    )

    I1 = intensity1[r1_min:r1_max, c1_min:c1_max]
    I2 = intensity2[r2_min:r2_max, c2_min:c2_max]

    A[s1] = I1 * region1.image
    B[s2] = I2 * region2.image

    # Remove dependence on absolute intensity scale
    if normalize:
        sum_A = A.sum()
        sum_B = B.sum()

        if sum_A > 0:
            A /= sum_A

        if sum_B > 0:
            B /= sum_B

    intersection = np.minimum(A, B).sum()
    union = np.maximum(A, B).sum()

    # weighted_dice = (
    #     2 * intersection / (A.sum() + B.sum())
    #     if (A.sum() + B.sum()) > 0
    #     else 0.0
    # )

    weighted_iou = intersection / union if union > 0 else 0.0

    return weighted_iou


class WatershedSegmentation_SingleLayer:
    def __init__(
        self,
        greystack: np.ndarray,
        px_size: float,
        max_noise_bkg: int,
        neuron_radius: float = 4,
        verbose=True,
    ):
        assert isinstance(greystack, np.ndarray)
        assert greystack.ndim == 2
        self.greystack = greystack
        self.greystack = np.clip(
            self.greystack, *np.quantile(self.greystack, [0.1, 0.99999])
        ).astype(greystack.dtype)

        # spatial conversion um -> px
        self._px_size = px_size
        self._n_rad = neuron_radius
        self.npx_rad = round(neuron_radius / px_size)
        self.npx_dia = 2 * self.npx_rad

        # parameters
        self.max_noise_bkg = max_noise_bkg
        self.verbose = verbose

    def preprocess(
        self,
        mask_sigma=1,  # in number of neuron radius
        order_width=1,  # in number of neuron radius
        order_domain_fracs: tuple[float, float] = (0.1, 0.9),
    ):
        # brain mask
        self.mask = (
            gaussian_filtering(
                self.greystack, mask_sigma * self.npx_rad, normalize=False
            )
            > self.max_noise_bkg
        )

        # equalize image
        footprint = disk(self.npx_dia)
        self.eqlized = rank.equalize(self.greystack, footprint=footprint)
        self.eqlized_smoothed = gaussian_filtering(self.eqlized, 1, normalize=True)

        # ordered filtering
        order_width = self.npx_rad * order_width
        self.ordered = complement(
            order_filtering(
                self.eqlized_smoothed,
                order_width + 1 if order_width % 2 == 0 else order_width,
                *order_domain_fracs,
            )
        )

        # apply mask
        self.preprocessed = self.ordered.copy()
        self.preprocessed[~self.mask] = 1

    def identify_seeds(
        self,
        min_area=1,
        min_intensity_threshold=0.2,
    ):
        local_minmas = label(
            local_minima(
                self.preprocessed,
                connectivity=1,
            )
        )

        local_min_regions = regionprops(
            local_minmas,
            intensity_image=self.preprocessed,
        )

        kept_localmin_regions = []
        for r in tqdm(local_min_regions, disable=not self.verbose):
            if r.area > min_area:
                kept_localmin_regions.append(r)
                continue
            if r.intensity_min < min_intensity_threshold:
                kept_localmin_regions.append(r)
        self.seeds = reconstruct_labels_from_regionprops(
            local_minmas, kept_localmin_regions
        )

    def watershed_firstpass(
        self,
        noise_threshold=300,
        radius_range=(1, 4),  # in number of neuron radius
        max_eccentricity=0.9,
    ):
        seg = watershed(
            self.preprocessed, markers=self.seeds, watershed_line=True, compactness=1
        )
        seg_regions = regionprops(seg, intensity_image=self.greystack)
        kept_seg_regions = []
        for r in tqdm(seg_regions, disable=not self.verbose):
            if r.intensity_max < noise_threshold:
                continue
            eqdiam = r.equivalent_diameter_area * self._px_size
            if (eqdiam < min(radius_range) * self._n_rad) or (
                eqdiam > max(radius_range) * self._n_rad
            ):
                continue
            if r.eccentricity > max_eccentricity:
                continue
            kept_seg_regions.append(r)

        self._segmented = reconstruct_labels_from_regionprops(seg, kept_seg_regions)
        self.seg1 = self._segmented.copy()

    def watershed_fromprevious(self, labels):
        raise NotImplementedError

    def run(
        self,
        mask_sigma=1,  # in number of neuron radius
        order_width=1,  # in number of neuron radius
        order_domain_fracs: tuple[float, float] = (0.1, 0.9),
        min_area=1,
        min_intensity_threshold=0.2,
        noise_threshold=300,
        radius_range=(1, 4),  # in number of neuron radius
        max_eccentricity=0.9,
    ):
        self.preprocess(mask_sigma, order_width, order_domain_fracs)
        self.identify_seeds(min_area, min_intensity_threshold)
        self.watershed_firstpass(
            noise_threshold,
            radius_range,
            max_eccentricity,
        )
        return self

    @property
    def segmented(self):
        """The segmentation map"""
        return self._segmented

    @segmented.setter
    def segmented(self, value):
        self._segmented = value
        del self._com
        del self._labels

    @property
    def com(self):
        if not hasattr(self, "_com"):
            props = regionprops(self._segmented, self.eqlized_smoothed)
            self._com = np.array([prop["centroid_weighted"] for prop in props])
            self._labels = np.array([prop["label"] for prop in props])
        return self._com

    def weighted_activity(
        self, hstack, cam, z, verbose=2, chunks_per_batch=1, time_range=None
    ):
        self._extractorAct = prepare_rois(
            hstack,
            regionprops(self._segmented, intensity_image=self.greystack),
            cam=cam,
            z=z,
            verbose=2 * self.verbose,
        )
        self.F = self._extractorAct.weighted_activity(
            chunks_per_batch=chunks_per_batch,
            time_range=time_range,
        )
        return self

    @property
    def labels(self):
        if not hasattr(self, "_labels"):
            props = regionprops(self._segmented)
            self._labels = np.array([prop["label"] for prop in props])
        return self._labels

    @property
    def kd_tree(self):
        if not hasattr(self, "_kd_tree"):
            self._kd_tree = KDTree(self.com)
        return self._kd_tree


class WatershedSegmentation_MultiLayers:
    def __init__(
        self,
        greystacks: np.ndarray,
        px_size: float,
        max_noise_bkg: int,
        neuron_radius: float = 4,
        mask_sigma=1,  # in number of neuron radius
        order_width=1,  # in number of neuron radius
        order_domain_fracs: tuple[float, float] = (0.1, 0.9),
        min_area=1,
        min_intensity_threshold=0.2,
        noise_threshold=300,
        radius_range=(1, 4),  # in number of neuron radius
        max_eccentricity=0.9,
    ):
        assert isinstance(greystacks, np.ndarray)
        assert greystacks.ndim == 3
        self.greystacks = greystacks

        # spatial conversion um -> px
        self._px_size = px_size
        self._n_rad = neuron_radius
        self.npx_rad = round(neuron_radius / px_size)
        self.npx_dia = 2 * self.npx_rad

        # parameters
        self.max_noise_bkg = max_noise_bkg
        self.run_params = {
            "mask_sigma": mask_sigma,
            "order_width": order_width,
            "order_domain_fracs": order_domain_fracs,
            "min_area": min_area,
            "min_intensity_threshold": min_intensity_threshold,
            "noise_threshold": noise_threshold,
            "radius_range": radius_range,
            "max_eccentricity": max_eccentricity,
        }

        # prepare multiple segmentations
        self.N = self.greystacks.shape[0]
        self.segmentations = [
            WatershedSegmentation_SingleLayer(
                self.greystacks[i, :, :],
                px_size=px_size,
                neuron_radius=neuron_radius,
                max_noise_bkg=max_noise_bkg,
                verbose=False,
            )
            for i in range(self.N)
        ]

    def _run_single(self, z):
        return self.segmentations[z].run(**self.run_params)

    def run(self):
        with Pool(processes=10) as pool:
            results = list(
                tqdm(pool.imap(self._run_single, range(self.N)), total=self.N)
            )
        del self.segmentations
        self.segmentations = results
        self._segmented = np.array([seg.segmented for seg in self.segmentations])
        # self._segmented = np.moveaxis(self._segmented, 0, -1)

    def _weighted_activity_single(self, z):
        return self.segmentations[z].weighted_activity(
            self._hstack,
            cam=self._cam,
            z=z,
            verbose=False,
            chunks_per_batch=self._chunks_per_batch,
            time_range=self._time_range,
        )

    def weighted_activity(self, hstack, cam, chunks_per_batch=1, time_range=None):
        self._hstack = hstack
        self._cam = cam
        self._chunks_per_batch = chunks_per_batch
        self._time_range = time_range
        with Pool(processes=10) as pool:
            results = list(
                tqdm(
                    pool.imap(self._weighted_activity_single, range(self.N)),
                    total=self.N,
                )
            )
        del self.segmentations
        self.segmentations = results
        self.F = np.concat([seg.F for seg in self.segmentations])

    @property
    def segmented(self):
        """The segmentation map"""
        self._segmented = np.array([seg.segmented for seg in self.segmentations])
        return self._segmented


def concensus_segmentation(
    ws1: WatershedSegmentation_SingleLayer,
    ws2: WatershedSegmentation_SingleLayer,
    search_radius: float = 20,  # in microns
    verbose=True,
):
    N1 = int(ws1.segmented.max())
    N2 = int(ws2.segmented.max())

    kd_query = ws1.kd_tree.query_ball_tree(
        ws2.kd_tree,
        search_radius / ws1._px_size,
    )

    wIOU = np.full((N1, N2), np.nan)
    CORR = np.full((N1, N2), np.nan)

    regions1 = regionprops(ws1.segmented, intensity_image=ws1.greystack)
    regions2 = regionprops(ws2.segmented, intensity_image=ws2.greystack)
    for i in tqdm(range(N1), disable=not verbose):
        js = kd_query[i]

        if len(js) < 0:
            continue
        region1 = regions1[i]

        for j in js:
            region2 = regions2[j]

            iou = intensity_weighted_overlap(
                region1, ws1.greystack, region2, ws2.greystack
            )
            if iou < 0.1:
                # print(f"passing i={i}, j={j}")
                continue
            wIOU[i, j] = iou
            CORR[i, j] = np.corrcoef(ws1.F[i], ws2.F[j])[0, 1]

    concensus_seg1 = np.zeros_like(ws1.segmented)
    concensus_seg2 = np.zeros_like(ws2.segmented)
    cores_counter = []

    k = 1
    for i in tqdm(range(N1), disable=not verbose):
        region1 = regions1[i]
        js = np.where(np.isfinite(wIOU[i]))[0]  # how many LC rois correspond to LS_i?
        njs = len(js)

        if njs == 0:  # no correspondence
            concensus_seg1[region1.slice][region1.image] = 0
            cores_counter.append((0, 0))

        elif njs == 1:  # 1:? correspondence
            j = js[0]  # the one LC correspondence
            region2 = regions2[j]
            iis = np.where(np.isfinite(wIOU[:, j]))[
                0
            ]  # how many LS rois also correspond to LC_j?
            nis = len(iis)

            if nis == 0:  # should be at least one correspondence
                raise TypeError(f"Inconsistency at LS={i} LC={j}.")

            elif nis == 1:  # 1:1 correspondence
                concensus_seg1[region1.slice][region1.image] = k
                concensus_seg2[region2.slice][region2.image] = k
                k += 1
                cores_counter.append((1, 1))

            else:  # 1:n correspondence : multiple LS_i correspond the LC_j
                c = np.corrcoef(np.vstack([ws2.F[j], ws1.F[iis]]))
                cf = c[np.triu_indices_from(c, k=+1)]
                if (cf > 0.8).all():  # all rois are correlated -> same neuron -> merge
                    concensus_seg2[region2.slice][region2.image] = k
                    for ii in iis:
                        r = regions1[ii]
                        concensus_seg1[r.slice][r.image] = k
                    k += 1
                    cores_counter.append((1, 1))
                elif (
                    c[0, 1:] > 0.8
                ).any():  # at least one rois is correlated -> same neuron -> merge
                    concensus_seg2[region2.slice][region2.image] = k
                    for ii in iis[np.where(c[0, 1:] > 0.8)[0]]:
                        r = regions1[ii]
                        concensus_seg1[r.slice][r.image] = k
                    k += 1
                    cores_counter.append((1, 1))
                else:
                    cores_counter.append((1, nis))

        else:  # n:? correspondence : more than one LC rois correspond to LS_i
            if (
                np.array([np.isfinite(wIOU[:, j]).sum() for j in js]) == 1
            ).all():  # all LC rois correspond to only 1 LS roi
                assert (
                    np.array([np.where(np.isfinite(wIOU[:, j]))[0][0] for j in js]) == i
                ).all()  # ==> n:1
                c = np.corrcoef(np.vstack([ws2.F[js], ws1.F[i]]))
                cf = c[np.triu_indices_from(c, k=+1)]
                if (cf > 0.8).all():  # all rois are correlated -> same neuron -> merge
                    concensus_seg1[region1.slice][region1.image] = k
                    for jj in js:
                        r = regions2[jj]
                        concensus_seg2[r.slice][r.image] = k
                    k += 1
                    cores_counter.append((1, 1))
                elif (
                    c[-1, :-1] > 0.8
                ).any():  # at least one rois is correlated -> same neuron -> merge
                    concensus_seg1[region1.slice][region1.image] = k
                    for jj in js[np.where(c[-1, :-1] > 0.8)[0]]:
                        r = regions2[jj]
                        concensus_seg2[r.slice][r.image] = k
                    k += 1
                    cores_counter.append((1, 1))
                else:
                    cores_counter.append((njs, 1))

            else:  # n:n correspondence
                pass

    cores_counter = np.unique(cores_counter, return_counts=True, axis=0)
    cores_counter = np.vstack(
        [cores_counter[0][:, 0], cores_counter[0][:, 1], cores_counter[1]]
    ).T

    # correction of small errors
    l1 = np.sort(np.unique(concensus_seg1))
    l2 = np.sort(np.unique(concensus_seg2))
    if len(l1) != len(l2):
        diffs = list(set(l1) ^ set(l2))
        for d in diffs:
            concensus_seg1[concensus_seg1 == d] = 0
            concensus_seg2[concensus_seg2 == d] = 0
        print(f"deleted inconsistent matches : {diffs}")

    return concensus_seg1, concensus_seg2, cores_counter
