import json
from pathlib import Path

import numpy as np


def parse_stytra_logs(stim_dir, N_trials=3):
    # getting stytra dump file
    stim_dir = Path(stim_dir)
    stim_json_path = list(stim_dir.glob("*.json"))[0]
    assert stim_json_path.exists()
    with open(stim_json_path, "r") as file:
        stim_json = json.load(file)

    # getting protocol name
    pname = stim_json["general"]["program_version"]["name"]

    # getting average dt for section with no time logging
    dt = []
    for part in stim_json["stimulus"]["log"]:
        if "df_param" in part.keys():
            t = part["df_param"]["t"]
            dt.append(np.mean(np.diff(t)))
    dt = np.mean(dt)

    # exporting stimulation time series
    TIME, VELX, VELY, DARK = [], [], [], []
    for part in stim_json["stimulus"]["log"]:
        name = part["name"]
        start, stop, duration = part["t_start"], part["t_stop"], part["duration"]
        if "df_param" in part.keys():
            t = np.array(part["df_param"]["t"]) + start
            vel_x, vel_y = part["df_param"]["vel_x"], part["df_param"]["vel_y"]
            dark = t * 0
        else:
            t = np.arange(start + dt, stop, dt)
            vel_x, vel_y = t * 0, t * 0
            dark = t * 0 + 1
        TIME.append(t)
        VELX.append(vel_x)
        VELY.append(vel_y)
        DARK.append(dark)
    TIME = np.concatenate(TIME)
    VELX = np.concatenate(VELX)
    VELY = np.concatenate(VELY)
    DARK = np.concatenate(DARK)

    # checking trials
    len_trial = len(TIME) // N_trials
    assert len(TIME) % len_trial == 0

    return {
        "name": pname,
        "time": TIME,
        "vel_x": VELX,
        "vel_y": VELY,
        "dark": DARK.astype(np.uint8),
        "N_trials": N_trials,
        "len_trials": len_trial,
    }
