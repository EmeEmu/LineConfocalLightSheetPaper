from pathlib import Path

import numpy as np

from . import io


def exp_smooth(trace, time_constant=26):
    """Exponential smoothing


    Parameters
    ----------
        trace: np.array,
            trace to smooth
        time_constant: float, optional (=2.6 default, GCaMP6s line of Migault et al., submitted)

    Returns
    ----------
        conv_trace:, float
            convolved trace
    """
    alpha_test = 1 - np.exp(
        -1 / time_constant
    )  # exponential decay time constant from Migault et al., 2018, biorxiv paper supp. methods (vestibular)
    k = lambda tau: alpha_test * (1 - alpha_test) ** tau
    k_len = len(trace) // 10
    kernel = np.hstack((np.zeros(k_len), k(np.arange(k_len))))
    conv_trace = np.convolve(trace, kernel, mode="same") / np.sum(kernel)
    return conv_trace


def building_regressors(run_path, kernel_decay=1.6):
    run_path = Path(run_path)
    assert run_path.exists()

    stim = io.dict_to_namespace(io.read_hdf5_group(run_path, "Stim"))
    params = io.dict_to_namespace(io.read_hdf5_group(run_path, "imaging_params"))

    d_dark = np.diff(stim.dark, prepend=1)
    dark_flash = np.clip(d_dark, 0, 2)
    light_flash = np.clip(-d_dark, 0, 2)
    assert (stim.len_trials * stim.N_trials) == len(stim.time)
    trials = np.concat(
        [np.ones(stim.len_trials, dtype=int) * i for i in range(stim.N_trials)]
    )

    fbOMR = np.abs(stim.vel_x) > 0
    fOMR = np.clip(stim.vel_x, 0, 10)
    bOMR = np.clip(-stim.vel_x, 0, 10)
    lrOMR = np.abs(stim.vel_y) > 0
    lOMR = np.clip(stim.vel_y, 0, 10)
    rOMR = np.clip(-stim.vel_y, 0, 10)

    tau = kernel_decay / params.cycletime
    R_dark_flash = exp_smooth(dark_flash, tau)
    R_light_flash = exp_smooth(light_flash, tau)
    R_fbOMR = exp_smooth(fbOMR, tau)
    R_fOMR = exp_smooth(fOMR, tau)
    R_bOMR = exp_smooth(bOMR, tau)
    R_lrOMR = exp_smooth(lrOMR, tau)
    R_lOMR = exp_smooth(lOMR, tau)
    R_rOMR = exp_smooth(rOMR, tau)

    n_brain_frames = int(io.read_hdf5_dataset(run_path, "/Brain/DoubleStack/shape")[2])
    n_dff_frames = io.read_hdf5_dataset(run_path, "/Brain/Postprocessed/dff_LC").shape[
        1
    ]
    skiped_frames = n_brain_frames - n_dff_frames
    brain_time = np.arange(skiped_frames, n_brain_frames) * params.cycletime

    bR_dark_flash = np.interp(brain_time, stim.time, R_dark_flash)
    bR_light_flash = np.interp(brain_time, stim.time, R_light_flash)
    bR_fbOMR = np.interp(brain_time, stim.time, R_fbOMR)
    bR_fOMR = np.interp(brain_time, stim.time, R_fOMR)
    bR_bOMR = np.interp(brain_time, stim.time, R_bOMR)
    bR_lrOMR = np.interp(brain_time, stim.time, R_lrOMR)
    bR_lOMR = np.interp(brain_time, stim.time, R_lOMR)
    bR_rOMR = np.interp(brain_time, stim.time, R_rOMR)
    b_trials = np.interp(brain_time, stim.time, trials, right=-1)
    b_dark = (np.interp(brain_time, stim.time, stim.dark) - bR_dark_flash) > 0.99

    for trial in range(stim.N_trials):
        mask = b_trials == trial
        bR_dark_flash[mask] = bR_dark_flash[mask] / bR_dark_flash[mask].max()
        bR_light_flash[mask] = bR_light_flash[mask] / bR_light_flash[mask].max()
        bR_fbOMR[mask] = bR_fbOMR[mask] / bR_fbOMR[mask].max()
        bR_fOMR[mask] = bR_fOMR[mask] / bR_fOMR[mask].max()
        bR_bOMR[mask] = bR_bOMR[mask] / bR_bOMR[mask].max()
        bR_lrOMR[mask] = bR_lrOMR[mask] / bR_lrOMR[mask].max()
        bR_lOMR[mask] = bR_lOMR[mask] / bR_lOMR[mask].max()
        bR_rOMR[mask] = bR_rOMR[mask] / bR_rOMR[mask].max()

    return {
        "t": brain_time,
        "dark_flash": bR_dark_flash,
        "light_flash": bR_light_flash,
        "fbOMR": bR_fbOMR,
        "fOMR": bR_fOMR,
        "bOMR": bR_bOMR,
        "lrOMR": bR_lrOMR,
        "lOMR": bR_lOMR,
        "rOMR": bR_rOMR,
        "dark": b_dark,
        "trials": b_trials,
    }
