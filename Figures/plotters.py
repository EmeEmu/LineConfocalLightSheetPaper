import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec


def colorbar(mappable, label="", **kwargs):
    """addapted from https://joseph-long.com/writing/colorbars/"""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    last_axes = plt.gca()
    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(mappable, cax=cax, label=label, **kwargs)

    plt.sca(last_axes)
    return cbar


def nRMSE(X, Y, X_opt=None, Y_opt=None):
    from sklearn.metrics import mean_squared_error

    # X, Y, X_opt, Y_opt = X.ravel(), Y.ravel(), X_opt.ravel(), Y_opt.ravel()
    X, Y = X.ravel(), Y.ravel()

    RMSE_ord = mean_squared_error(X, Y, squared=False)

    if (X_opt is None) and (Y_opt is None):  # no optimal so optimal is perfect fit
        RMSE_opt = 0
    elif (X_opt is None) and (Y_opt is not None):  # optimal Ys were given for X
        Y_opt = Y_opt.ravel()
        RMSE_opt = mean_squared_error(X, Y_opt, squared=False)
    elif (X_opt is not None) and (
        Y_opt is not None
    ):  # optimal [Xs,Ys] pairs were given
        X_opt = X_opt.ravel()
        Y_opt = Y_opt.ravel()
        RMSE_opt = mean_squared_error(X_opt, Y_opt, squared=False)
    else:
        raise TypeError()

    Xrand, Yrand = X.copy(), Y.copy()
    np.random.shuffle(Xrand)
    np.random.shuffle(Yrand)
    RMSE_shuf = mean_squared_error(Xrand, Yrand, squared=False)

    return 1 - (RMSE_ord - RMSE_shuf) / (RMSE_opt - RMSE_shuf)


def id_checker(
    X,
    Y,
    ax=None,
    labels=None,
    N_thesh=1.0e4,
    bins=100,
    nrmse=None,
    loglog=False,
    **kwargs,
):
    X = X.ravel()
    Y = Y.ravel()

    if ax is None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()

    mmin, mmax = min(X.min(), Y.min()), max(X.max(), Y.max())
    if not loglog:
        ax.set_xlim(mmin, mmax)
        ax.set_ylim(mmin, mmax)

    N = len(X)
    if N < N_thesh:
        ax.plot([mmin, mmax], [mmin, mmax], color="grey", zorder=0)
        ax.scatter(X, Y, s=1, zorder=1, **kwargs)
        if loglog:
            ax.set_xscale("log")
            ax.set_yscale("log")
    else:
        ax.hist2d(X, Y, bins=np.linspace(mmin, mmax, bins), norm=LogNorm(), **kwargs)
        ax.plot([mmin, mmax], [mmin, mmax], color="k", alpha=0.5)

    if labels is not None:
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])

    if nrmse is None:
        nrmse = nRMSE(X, Y)

    ax.text(
        0.95,
        0.05,
        f"nRMSE = {nrmse:0.4f}",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        bbox={"facecolor": "white", "alpha": 0.9, "pad": 2},
    )

    return ax


def legend(ax, correct_alpha=False):
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    leg = ax.legend(by_label.values(), by_label.keys())
    if correct_alpha:
        for lh in leg.legendHandles:
            lh.set_alpha(1)


def corr_matrix(X, ax=None, order=False):
    if ax is None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()

    if isinstance(order, np.ndarray):
        X = X[order][:, order]
    elif order == True:
        from scipy.cluster import hierarchy

        Z = hierarchy.ward(1 - X)
        order = hierarchy.leaves_list(hierarchy.optimal_leaf_ordering(Z, X))
        X = X[order][:, order]

    a = ax.imshow(X, cmap="seismic", vmin=-1, vmax=+1, aspect="equal")
    colorbar(a, label="Pearson Correlation")

    return ax, order


def joint_marginal_hist(
    x,
    y,
    bins=50,
    *,
    xlog=False,
    ylog=False,
    joint_lognorm=False,
    cmap="viridis",
    density=False,
    figsize=(7, 7),
    marginal_size=1.5,
    space=0.08,
    vmin=None,
    vmax=None,
    xlabel=None,
    ylabel=None,
    colorbar=True,
):
    """
    Plot a 2D joint histogram with marginal histograms.

    Parameters
    ----------
    x, y : array-like
        1D arrays of equal length.

    bins : int or (int, int) or (array, array), default=50
        Histogram bin specification.

        - int:
            Same number of bins for x and y.
        - (nx, ny):
            Number of bins independently for x and y.
        - (x_edges, y_edges):
            Explicit bin edges.

        When xlog/ylog=True and an integer number of bins is supplied,
        logarithmically spaced bin edges are constructed automatically.

    xlog, ylog : bool, default=False
        Use logarithmic x and/or y axes. Corresponding histogram bins
        are logarithmically spaced.

    joint_lognorm : bool, default=False
        If True, use matplotlib.colors.LogNorm for the color normalization
        of the joint histogram.

    cmap : str or Colormap, default="viridis"
        Colormap for the joint histogram.

    density : bool, default=False
        Passed to numpy.histogram / numpy.histogram2d.

    figsize : tuple, default=(7, 7)
        Figure size.

    marginal_size : float, default=1.5
        Relative size of the marginal axes compared with the joint axis.

    space : float, default=0.08
        Spacing between the joint and marginal plots.

    vmin, vmax : float or None
        Color normalization limits.

    xlabel, ylabel : str or None
        Axis labels.

    colorbar : bool, default=True
        Add a colorbar for the joint histogram.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : dict
        Dictionary containing:
            axes["joint"]
            axes["x_marginal"]
            axes["y_marginal"]
            axes["colorbar"]  (None if colorbar=False)
    """

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    if x.size != y.size:
        raise ValueError(f"x and y must have the same size; got {x.size} and {y.size}.")

    # Remove NaN / inf pairs
    valid = np.isfinite(x) & np.isfinite(y)

    if xlog:
        valid &= x > 0
    if ylog:
        valid &= y > 0

    x = x[valid]
    y = y[valid]

    if x.size == 0:
        raise ValueError("No valid data points remain after filtering.")

    # ------------------------------------------------------------------
    # Build bins
    # ------------------------------------------------------------------
    def make_edges(data, nbins, log):
        if np.ndim(nbins) > 0:
            # Explicit edges
            return np.asarray(nbins)

        nbins = int(nbins)

        if log:
            dmin = data.min()
            dmax = data.max()

            if dmin == dmax:
                raise ValueError("Cannot construct logarithmic bins for constant data.")

            return np.geomspace(dmin, dmax, nbins + 1)

        return np.linspace(data.min(), data.max(), nbins + 1)

    if np.isscalar(bins):
        xbins = bins
        ybins = bins
    else:
        if len(bins) != 2:
            raise ValueError("bins must be an int or a two-element tuple.")
        xbins, ybins = bins

    xedges = make_edges(x, xbins, xlog)
    yedges = make_edges(y, ybins, ylog)

    # ------------------------------------------------------------------
    # Histograms
    # ------------------------------------------------------------------
    H, _, _ = np.histogram2d(
        x,
        y,
        bins=(xedges, yedges),
        density=density,
    )

    hx, _ = np.histogram(
        x,
        bins=xedges,
        density=density,
    )

    hy, _ = np.histogram(
        y,
        bins=yedges,
        density=density,
    )

    # ------------------------------------------------------------------
    # Figure layout
    #
    #   +----------------------+---+
    #   |    x marginal        |   |
    #   +----------------------+---+
    #   |                      | y |
    #   |       joint          | m |
    #   |                      | a |
    #   +----------------------+---+
    #
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=figsize)

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=(4, marginal_size),
        height_ratios=(marginal_size, 4),
        hspace=space,
        wspace=space,
    )

    ax_joint = fig.add_subplot(gs[1, 0])
    ax_x = fig.add_subplot(gs[0, 0], sharex=ax_joint)
    ax_y = fig.add_subplot(gs[1, 1], sharey=ax_joint)

    # Empty upper-right GridSpec cell
    ax_empty = fig.add_subplot(gs[0, 1])
    ax_empty.axis("off")

    # ------------------------------------------------------------------
    # Joint histogram
    # ------------------------------------------------------------------
    norm = None

    if joint_lognorm:
        positive = H[H > 0]

        if positive.size == 0:
            raise ValueError(
                "LogNorm requested, but the histogram contains no " "positive values."
            )

        log_vmin = positive.min() if vmin is None else vmin
        log_vmax = positive.max() if vmax is None else vmax

        norm = LogNorm(
            vmin=log_vmin,
            vmax=log_vmax,
        )

        # Mask empty bins so LogNorm never sees zero
        H_plot = np.ma.masked_less_equal(H, 0)

        mesh = ax_joint.pcolormesh(
            xedges,
            yedges,
            H_plot.T,
            cmap=cmap,
            norm=norm,
            shading="auto",
        )

    else:
        mesh = ax_joint.pcolormesh(
            xedges,
            yedges,
            H.T,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
        )

    # ------------------------------------------------------------------
    # Marginal histograms
    # ------------------------------------------------------------------
    xwidths = np.diff(xedges)
    ywidths = np.diff(yedges)

    ax_x.bar(
        xedges[:-1],
        hx,
        width=xwidths,
        align="edge",
        color="k",
    )

    ax_y.barh(
        yedges[:-1],
        hy,
        height=ywidths,
        align="edge",
        color="k",
    )

    # ------------------------------------------------------------------
    # Log axes
    # ------------------------------------------------------------------
    if xlog:
        ax_joint.set_xscale("log")
        ax_x.set_xscale("log")

    if ylog:
        ax_joint.set_yscale("log")
        ax_y.set_yscale("log")

    # Marginal limits exactly follow histogram edges
    ax_joint.set_xlim(xedges[0], xedges[-1])
    ax_joint.set_ylim(yedges[0], yedges[-1])

    # ------------------------------------------------------------------
    # Labels / cosmetics
    # ------------------------------------------------------------------
    if xlabel is not None:
        ax_joint.set_xlabel(xlabel)

    if ylabel is not None:
        ax_joint.set_ylabel(ylabel)

    # Avoid duplicated tick labels
    ax_x.tick_params(axis="x", labelbottom=False)
    ax_y.tick_params(axis="y", labelleft=False)

    ax_x.set_ylabel("Density" if density else "Count")
    ax_y.set_xlabel("Density" if density else "Count")

    # ------------------------------------------------------------------
    # Colorbar
    # ------------------------------------------------------------------
    cbar = None

    if colorbar:
        cbar = fig.colorbar(
            mesh,
            ax=[ax_joint, ax_x, ax_y],
            pad=0.02,
            fraction=0.04,
        )
        cbar.set_label("Density" if density else "Count")

    axes = {
        "joint": ax_joint,
        "x_marginal": ax_x,
        "y_marginal": ax_y,
        "colorbar": cbar,
    }

    return fig, axes


def rasterize(fig):
    import matplotlib.collections as Coll

    for ax in fig.axes:
        for c in ax.collections:
            if isinstance(c, Coll.QuadMesh):
                c.set_rasterized(True)
            if isinstance(c, Coll.PathCollection):
                c.set_rasterized(True)
