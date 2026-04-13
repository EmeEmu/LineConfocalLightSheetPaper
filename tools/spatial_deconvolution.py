import numpy as np
from scipy import fft
from skimage.filters import gaussian


def estimate_kernel_weiner(I_c, I_s, alpha=1.0e-2):
    C = fft.fft2(I_c)
    S = fft.fft2(I_s)

    C_conj = np.conjugate(C)
    denom = np.abs(C) ** 2 + alpha
    K_hat = (C_conj / denom) * S
    k = np.real(fft.ifft2(K_hat))
    return fft.fftshift(k)


def estimate_kernel_tikhonov(I_c, I_s, lam=1.0e-2):
    C = fft.fft2(I_c)
    S = fft.fft2(I_s)

    C_conj = np.conjugate(C)

    Nx, Ny = I_c.shape
    fx = fft.fftfreq(Nx).reshape(-1, 1)
    fy = fft.fftfreq(Ny).reshape(1, -1)

    R = fx**2 + fy**2

    denom = np.abs(C) ** 2 + lam * R
    denom[denom == 0] = 1.0e-12

    K_hat = (C_conj * S) / denom
    k = np.real(fft.ifft2(K_hat))

    return fft.fftshift(k)


def crop_center(img, crop_size=25):
    cx, cy = img.shape[0] // 2, img.shape[1] // 2
    half = crop_size // 2
    return img[cx - half : cx + half + 1, cy - half : cy + half + 1]


def mean_radial_profile(img):
    nx, ny = img.shape
    centerx, centery = nx // 2, ny // 2

    x, y = np.indices((nx, ny))
    r = np.sqrt((x - centerx) ** 2 + (y - centery) ** 2)
    rint = r.astype(np.int32)
    r_max = rint.max()

    radial_count = np.bincount(rint.ravel())
    radial_sum = np.bincount(rint.ravel(), weights=img.ravel())
    radial_count[radial_count == 0] = 1

    radial_profile = radial_sum / radial_count
    r_vals = np.arange(r_max + 1)

    return r_vals, radial_profile
