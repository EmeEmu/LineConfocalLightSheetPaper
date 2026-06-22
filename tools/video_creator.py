from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Literal, Sequence

import matplotlib.animation as animation
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

LocalizedAxis = Literal["columns", "rows", "column", "row", "cols", "col"]


def make_scientific_recording_video(
    frame_at_time: Callable[[float], np.ndarray],
    start_time_s: float,
    stop_time_s: float,
    pixel_size_um: float,
    scalebar_width_um: float,
    recording_frequency_hz: float,
    acceleration_factor: float,
    cmap: str = "gray",
    title: str = "",
    output_path: str | Path | None = None,
    localized_titles: Sequence[str] | None = None,
    localized_axis: LocalizedAxis | None = None,
    single_frame: bool = False,
    *,
    dpi: int = 150,
    figsize: tuple[float, float] = (7.5, 6.0),
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label: str = "pixel value",
    crf: int = 18,
    preset: str = "medium",
) -> Path | plt.Figure:
    """
    Create a browser-friendly MP4 from a raw 2D recording frame generator.

    Acceleration is implemented by encoding every raw sample but changing
    the output video frame rate:

        output_fps = recording_frequency_hz * acceleration_factor

    The time interval is half-open: [start_time_s, stop_time_s).
    """

    if stop_time_s <= start_time_s:
        raise ValueError("stop_time_s must be greater than start_time_s.")
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive.")
    if scalebar_width_um <= 0:
        raise ValueError("scalebar_width_um must be positive.")
    if recording_frequency_hz <= 0:
        raise ValueError("recording_frequency_hz must be positive.")
    if acceleration_factor <= 0:
        raise ValueError("acceleration_factor must be positive.")

    # One video frame per original recording sample.
    eps = 10 * np.finfo(float).eps
    first_sample = math.ceil(start_time_s * recording_frequency_hz - eps)
    stop_sample_exclusive = math.ceil(stop_time_s * recording_frequency_hz - eps)

    sample_indices = np.arange(first_sample, stop_sample_exclusive, dtype=np.int64)
    if sample_indices.size == 0:
        raise ValueError("The requested interval contains no recording samples.")

    sample_times = sample_indices / recording_frequency_hz

    first_t = float(sample_times[0])
    first_frame = np.asarray(frame_at_time(first_t))

    if first_frame.ndim != 2:
        raise ValueError("frame_at_time(t) must return a 2D array.")
    if not np.isfinite(first_frame).any():
        raise ValueError("The first frame contains no finite values.")

    height_px, width_px = first_frame.shape
    width_um = width_px * pixel_size_um
    height_um = height_px * pixel_size_um

    if scalebar_width_um >= width_um:
        raise ValueError("scalebar_width_um must be smaller than the image width.")

    if vmin is None:
        vmin = float(np.nanmin(first_frame))
    if vmax is None:
        vmax = float(np.nanmax(first_frame))

    if vmin == vmax:
        delta = 1.0 if vmin == 0 else abs(vmin) * 0.01
        vmin -= delta
        vmax += delta

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="black")

    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=(1.0, 0.045),
        left=0.045,
        right=0.91,
        bottom=0.06,
        top=0.87,
        wspace=0.06,
    )

    ax = fig.add_subplot(gs[0, 0], facecolor="black")
    cax = fig.add_subplot(gs[0, 1], facecolor="black")

    im = ax.imshow(
        first_frame,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        extent=(0, width_um, height_um, 0),
        origin="upper",
    )

    ax.set_xlim(0, width_um)
    ax.set_ylim(height_um, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.suptitle(title, color="white", fontsize=14, y=0.965)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(colorbar_label, color="white")
    cbar.ax.tick_params(colors="white")
    for spine in cbar.ax.spines.values():
        spine.set_edgecolor("white")

    stroke = [pe.Stroke(linewidth=3, foreground="black"), pe.Normal()]

    # Scale bar in physical units.
    pad_um = 0.045 * min(width_um, height_um)
    bar_x1 = width_um - pad_um
    bar_x0 = bar_x1 - scalebar_width_um
    bar_y = height_um - pad_um

    (scale_line,) = ax.plot(
        [bar_x0, bar_x1],
        [bar_y, bar_y],
        color="white",
        linewidth=4,
        solid_capstyle="butt",
    )
    scale_line.set_path_effects(
        [pe.Stroke(linewidth=6, foreground="black"), pe.Normal()]
    )

    ax.text(
        0.5 * (bar_x0 + bar_x1),
        bar_y - 0.025 * height_um,
        f"{scalebar_width_um:g} µm",
        color="white",
        ha="center",
        va="bottom",
        fontsize=10,
        path_effects=stroke,
    )

    # Optional localized titles for stitched recordings.
    # Width/height per tile is inferred from the number of labels.
    if localized_titles is not None:
        if localized_axis is None:
            raise ValueError(
                "localized_axis must be provided when localized_titles is provided."
            )

        labels = list(localized_titles)
        if len(labels) == 0:
            raise ValueError("localized_titles cannot be empty.")

        axis_name = localized_axis.lower()

        if axis_name in {"columns", "column", "cols", "col"}:
            for i, label in enumerate(labels):
                ax.text(
                    (i + 0.5) / len(labels),
                    1.018,
                    label,
                    transform=ax.transAxes,
                    color="white",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    clip_on=False,
                    path_effects=stroke,
                )

        elif axis_name in {"rows", "row"}:
            for i, label in enumerate(labels):
                ax.text(
                    -0.018,
                    1.0 - (i + 0.5) / len(labels),
                    label,
                    transform=ax.transAxes,
                    color="white",
                    ha="right",
                    va="center",
                    fontsize=10,
                    clip_on=False,
                    path_effects=stroke,
                )

        else:
            raise ValueError("localized_axis must be 'columns' or 'rows'.")

    status_text = ax.text(
        0.012,
        0.018,
        "",
        transform=ax.transAxes,
        color="white",
        ha="left",
        va="bottom",
        fontsize=10,
        family="monospace",
        bbox={
            "facecolor": "black",
            "alpha": 0.55,
            "edgecolor": "none",
            "pad": 4,
        },
    )

    def update_frame(frame: np.ndarray, t_s: float) -> None:
        frame = np.asarray(frame)

        if frame.shape != first_frame.shape:
            raise ValueError(
                f"All frames must have shape {first_frame.shape}; "
                f"got {frame.shape} at t={t_s}."
            )

        im.set_data(frame)
        status_text.set_text(f"t = {t_s:.3f} s\n{acceleration_factor:g}× real time")

    update_frame(first_frame, first_t)

    if single_frame:
        return fig

    if output_path is None:
        raise ValueError("output_path is required when single_frame=False.")

    output_path = Path(output_path)
    if output_path.suffix.lower() != ".mp4":
        output_path = output_path.with_suffix(".mp4")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not animation.FFMpegWriter.isAvailable():
        raise RuntimeError(
            "Matplotlib cannot find ffmpeg. Install ffmpeg or configure "
            "matplotlib.rcParams['animation.ffmpeg_path']."
        )

    output_fps = float(recording_frequency_hz) * float(acceleration_factor)

    writer = animation.FFMpegWriter(
        fps=output_fps,
        codec="libx264",
        bitrate=-1,
        metadata={"title": title},
        extra_args=[
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-crf",
            str(crf),
            "-preset",
            preset,
        ],
    )

    with writer.saving(fig, str(output_path), dpi=dpi):
        writer.grab_frame(facecolor=fig.get_facecolor())

        for t_s in sample_times[1:]:
            update_frame(frame_at_time(float(t_s)), float(t_s))
            writer.grab_frame(facecolor=fig.get_facecolor())

    plt.close(fig)
    return output_path
