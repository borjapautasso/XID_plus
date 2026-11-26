import numpy as np
from numpy.typing import NDArray, ArrayLike
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, CenteredNorm
from xidpp.prior import Prior
from xidpp.posterior import Posterior
import xidpp.posterior_maps as postmaps
import warnings

def _cubehelix_rgb(x, gamma=1.0, start=0.5, rot=-0.75, hue=0.8):
    """Cubehelix RGB values (Green 2011) at positions x in [0, 1]."""
    xg = x**gamma
    amp = hue * xg * (1 - xg) / 2
    phi = 2 * np.pi * (start / 3 + rot * x)
    cos, sin = np.cos(phi), np.sin(phi)
    rgb = np.stack([xg + amp * (-0.14861 * cos + 1.78277 * sin),
                    xg + amp * (-0.29227 * cos - 0.90649 * sin),
                    xg + amp * (1.97294 * cos)], axis=-1)

    return np.clip(rgb, 0, 1)

xid_cmap = ListedColormap(_cubehelix_rgb(np.linspace(0.85, 0.15, 256)))

xid_diverging_cmap = LinearSegmentedColormap.from_list("xid_diverging",
                                                       [(0.0,      "#3f7f93"),   # blue end (hue 220)
                                                        (126/254,  "#eff1f2"),   # blue side, near-white
                                                        (127/254,  "#f2f2f2"),   # centre, light grey
                                                        (128/254,  "#f2f0f0"),   # red side, near-white
                                                        (1.0,      "#c3553a")],  # red end (hue 20)
                                                        )


def plot_prior_map(prior: Prior,
                   show_sources: bool = False,
                   show_cbar: bool = True,
                   ra_lims: tuple[float, float]|None = None,
                   dec_lims: tuple[float, float]|None = None,
                   cbar_kw: dict|None = None,
                   **kwargs,
                   ):
    cbar_kw = {"label": "Observed Flux [mJy/beam]",
               **(cbar_kw or {})}

    fig, ax = _plot_map(prior.map_flux, prior,
                        show_sources = show_sources,
                        show_cbar = show_cbar,
                        ra_lims = ra_lims,
                        dec_lims = dec_lims,
                        cbar_kw = cbar_kw,
                        **kwargs)
    return fig, ax


def plot_median_map(prior: Prior,
                    posterior: Posterior,
                    show_sources: bool = False,
                    show_cbar: bool = True,
                    ra_lims: tuple[float, float]|None = None,
                    dec_lims: tuple[float, float]|None = None,
                    cbar_kw: dict|None = None,
                    **kwargs,
                    ):
    median_map = postmaps.median_predicted_map(prior, posterior)

    cbar_kw = {"label": "Modelled Flux [mJy/beam]",
               **(cbar_kw or {})}

    fig, ax = _plot_map(median_map, prior,
                        show_sources = show_sources,
                        show_cbar = show_cbar,
                        ra_lims = ra_lims,
                        dec_lims = dec_lims,
                        cbar_kw = cbar_kw,
                        **kwargs)
    return fig, ax


def plot_residual_map(prior: Prior,
                      posterior: Posterior,
                      show_sources: bool = False,
                      show_cbar: bool = True,
                      ra_lims: tuple[float, float]|None = None,
                      dec_lims: tuple[float, float]|None = None,
                      imshow_kw: dict|None = None,
                      cbar_kw: dict|None = None,
                      **kwargs,
                      ):
    median_map = postmaps.median_predicted_map(prior, posterior)
    residual_map = prior.map_flux - median_map

    imshow_kw = {"cmap": xid_diverging_cmap,
                 "norm": CenteredNorm(0),
                 **(imshow_kw or {})}
    cbar_kw = {"label": "Observed - Model Flux [mJy/beam]",
               **(cbar_kw or {})}

    fig, ax = _plot_map(residual_map, prior,
                        show_sources = show_sources,
                        show_cbar = show_cbar,
                        ra_lims = ra_lims,
                        dec_lims = dec_lims,
                        imshow_kw = imshow_kw,
                        cbar_kw = cbar_kw,
                        **kwargs)
    return fig, ax


def plot_pval_map(prior: Prior,
                  posterior: Posterior,
                  show_sources: bool = False,
                  show_cbar: bool = True,
                  ra_lims: tuple[float, float]|None = None,
                  dec_lims: tuple[float, float]|None = None,
                  imshow_kw: dict|None = None,
                  cbar_kw: dict|None = None,
                  **kwargs,
                  ):
    rep_maps = postmaps.replicated_maps(prior, posterior)
    pvals = postmaps.bayesian_pvals_sigma(prior.map_flux, rep_maps)

    imshow_kw = {"cmap": xid_diverging_cmap,
                 "vmin": -6,
                 "vmax": 6,
                 **(imshow_kw or {})}
    cbar_kw = {"label": "Bayesian p-value [$\\sigma$]",
               **(cbar_kw or {})}

    fig, ax = _plot_map(pvals, prior,
                        show_sources = show_sources,
                        show_cbar = show_cbar,
                        ra_lims = ra_lims,
                        dec_lims = dec_lims,
                        imshow_kw = imshow_kw,
                        cbar_kw = cbar_kw,
                        **kwargs)
    return fig, ax


def _plot_map(data: NDArray,
              prior: Prior,
              show_sources: bool = False,
              show_cbar: bool = True,
              ra_lims: tuple[float, float]|None = None,
              dec_lims: tuple[float, float]|None = None,
              auto_vscale: bool = False,
              fig_kw: dict|None = None,
              subplot_kw: dict|None = None,
              imshow_kw: dict|None = None,
              source_kw: dict|None = None,
              cbar_kw: dict|None = None,
              ):
    data_grid, x0, y0 = prior.build_pix_grid(data, fill = np.nan)

    ny, nx = data_grid.shape

    wcs = prior.wcs[y0:y0 + ny, x0:x0 + nx]
    ra_c, dec_c = wcs.pixel_to_world_values((nx - 1) / 2, (ny - 1) / 2)

    fig_kw = {"layout": "compressed",
              **(fig_kw or {})}
    subplot_kw = {**(subplot_kw or {}),
                  "projection": wcs}
    imshow_kw = {"origin": "lower",
                 "cmap": xid_cmap,
                 "interpolation": "nearest",
                 **(imshow_kw or {})}
    source_kw = {"s": 10,
                 "marker": "x",
                 "fc": "tab:pink",
                 **(source_kw or {})}
    cbar_kw = {"location": "top",
               **(cbar_kw or {})}

    fig, ax = plt.subplots(subplot_kw = subplot_kw, **fig_kw)

    # Get inputted norm before imshow changes. To see about vscaling later
    norm = imshow_kw.get("norm")
    auto_centred = isinstance(norm, CenteredNorm) and norm.halfrange is None
    user_scaled = ("vmin" in imshow_kw or "vmax" in imshow_kw
                   or ("norm" in imshow_kw and not auto_centred))

    im = ax.imshow(data_grid, **imshow_kw)

    if show_sources:
        ax.scatter(prior.src_x - x0, prior.src_y - y0, **source_kw)

    if show_cbar:
        fig.colorbar(im, ax = ax, **cbar_kw)

    ax.tick_params(which = "both", direction = "in")

    ax.coords[0].set_major_formatter("d.dd")
    ax.coords[1].set_major_formatter("d.dd")

    if ra_lims is not None:
        x, _ = wcs.world_to_pixel_values(np.asarray(ra_lims), np.full(2, dec_c))
        xlim = tuple(np.sort(x))
        ax.set_xlim(*xlim)

    if dec_lims is not None:
        _, y = wcs.world_to_pixel_values(np.full(2, ra_c), np.asarray(dec_lims))
        ylim = tuple(np.sort(y))
        ax.set_ylim(*ylim)

    if auto_vscale:
        if user_scaled:
            warnings.warn("`auto_vscale` ignored: an explicit `vmin`, `vmax`, or `norm` was given")
        else:
            visible = _visible_pixels(data_grid, ax.get_xlim(), ax.get_ylim())

            if auto_centred:
                halfrange = np.nanmax(np.abs(visible - im.norm.vcenter))
                if np.isfinite(halfrange) and halfrange > 0:
                    im.norm.halfrange = halfrange
            else:
                low, high = np.nanmin(visible), np.nanmax(visible)
                if np.isfinite(low) and np.isfinite(high) and low < high:
                    im.set_clim(low, high)

    return fig, ax

def _visible_pixels(grid, xlim, ylim):
    """Sub-array of grid whose pixels overlap the given axis limits."""
    ny, nx = grid.shape
    # pixel i covers [i - 0.5, i + 0.5]
    x0 = max(int(np.floor(min(xlim) + 0.5)), 0)
    x1 = min(int(np.floor(max(xlim) + 0.5)) + 1, nx)
    y0 = max(int(np.floor(min(ylim) + 0.5)), 0)
    y1 = min(int(np.floor(max(ylim) + 0.5)) + 1, ny)

    return grid[y0:y1, x0:x1]