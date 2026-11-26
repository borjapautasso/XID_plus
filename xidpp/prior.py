from astropy.coordinates import SkyCoord, search_around_sky
from astropy.units import arcsec
from astropy.wcs import WCS
from astropy.io import fits
import jax # Can remove after removing the old methods
from scipy.ndimage import maximum_filter, map_coordinates
import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from xidpp import moc_routines
from numpy.typing import NDArray, ArrayLike
from pymoc import MOC


class Prior:
    """
    Contains the image and prior source information used by XID+.

    The prior is initialised with the image and noise maps and corresponding WCS information.
    Source catalogue information is added separately via :meth:`set_catalogue`.

    Attributes
    ----------
    map_x, map_y : np.ndarray of int
        Pixel coordinates of the kept (i.e. unmasked, within MOC) map pixels.
        Set in ``__init__``, trimmed in ``cut_map``.
    map_flux, map_noise : np.ndarray of float
        Flux and noise value of each kept map pixel.
        Set in ``__init__``, trimmed in ``cut_map``.
    wcs : astropy.wcs.WCS
        Astropy WCS object defining the map.
        Set in ``__init__``.
    header : fits.Header
        FITS header of the map.
        Set in ``__init__``.
    moc : pymoc.MOC
        MOC defining area being kept.
        Set in ``__init__`` and/or ``set_catalogue``.
    npix : int
        Number of kept map pixels.
        Set in ``__init__``, trimmed in ``cut_map``.
    fwhm : float or None
        FWHM of the map beam, in arcseconds. Used to expand map and/or catalogue in ``cut_prior``.
        Set in ``__init__``.

    src_x, src_y : np.ndarray of float
        Pixel coordinates of the sources.
        Set in ``set_catalogue``, trimmed in ``cut_catalogue``.
    src_ra, src_dec : np.ndarray of float
        Sky coordinates of the sources, in degrees.
        Set in ``set_catalogue``, trimmed in ``cut_catalogue``.
    src_id : np.ndarray of int
        Unique ID of each source.
        Set in ``set_catalogue``, trimmed in ``cut_catalogue``.
    nsrc : int
        Number of sources.
        Set in ``set_catalogue``, trimmed in ``cut_catalogue``.
    cat_name : str or None
        Name of input catalogue.
        Set in ``set_catalogue``.
    flux_lower, flux_upper : np.ndarray of float
        Lower and upper flux limit of each source. Defaults to 0 and 1,000 respectively.
        Set in ``set_catalogue``, ``flux_upper`` is recomputed in ``compute_upper_lims``.
    flux_mu, flux_sigma : np.ndarray of float or None
        Mean and standard deviation of the prior flux information for each source.
        Set in ``set_catalogue``.
    z_mu, z_sigma : np.ndarray of float or None
        Mean and standard deviation of the prior redshift information for each source.
        Set in ``set_catalogue``.

    prf : np.ndarray of float
        PRF array.
        Set in ``set_prf``.
    prf_x, prf_y : np.ndarray of float
        x and y axis pixel coordinates of the PRF array.
        Set in ``set_prf``.

    bkg_mu, bkg_sigma : float
        Mean and standard deviation of the prior background information.
        Set in ``set_bkg``.

    amat_data : np.ndarray of float
        PRF strength of each source/pixel pair in the sparse pointing matrix.
        Set in ``compute_pointing_matrix``.
    amat_row : np.ndarray of int
        Index into the map pixel list (i.e. ``map_x``/``map_y``) of each source/pixel pair.
        Set in ``compute_pointing_matrix``.
    amat_col : np.ndarray of int
        Index into the source list (i.e. ``src_x``/``src_y``) of each source/pixel pair.
        Set in ``compute_pointing_matrix``.
    """

    def __init__(
        self,
        image: NDArray,
        noise: NDArray,
        header: fits.Header,
        moc: MOC|None = None,
        fwhm: float|None = None,
        ) -> None:
        """
        Initialise Prior object.

        Sets up the ``Prior`` object with the map data. Takes both an image (i.e. flux) map, and a
        noise/error map.
        Any pixel with a non-finite value (i.e. nan or inf) in either map, or with exactly zero
        noise is treated as unusable, and are masked out.

        Parameters
        ----------
        image : np.ndarray
            Image map.
        noise : np.ndarray
            Noise map.
        header : fits.Header
            FITS Header object associated with image, used to make WCS object.
        moc : pymoc.MOC, optional
            MOC object which defines the area being kept.
        fwhm : float, optional
            FWHM of the map beam, in arcseconds.
        """
        # TODO: Should make all input functions (i.e. init and all the sets) more robust
        self.header = header
        self.wcs = WCS(self.header)

        x_pix, y_pix = np.meshgrid(np.arange(self.wcs.pixel_shape[0]), np.arange(self.wcs.pixel_shape[1]))

        self.map_x = x_pix.flatten()
        self.map_y = y_pix.flatten()

        self.map_flux = np.asarray(image, dtype = np.float64).flatten()
        self.map_noise = np.asarray(noise, dtype = np.float64).flatten()

        # Mask out any pixels with non-finite values (in either map), or with exactly 0 noise
        bad_mask = ~np.isfinite(self.map_flux) | ~np.isfinite(self.map_noise) | (self.map_noise == 0)

        if bad_mask.any():
            # TODO: Should probably explicitly print saying X many pixels removed ... should probably start a log :/
            self.map_x = self.map_x[~bad_mask]
            self.map_y = self.map_y[~bad_mask]
            self.map_flux = self.map_flux[~bad_mask]
            self.map_noise = self.map_noise[~bad_mask]

        self.npix = self.map_flux.size

        self.fwhm = fwhm

        if moc is not None:
            self.moc = moc
            self.cut_map()

    def set_catalogue(
            self,
            ra: NDArray,
            dec: NDArray,
            cat_name: str|None = None,
            src_id: NDArray|None = None,
            flux_lower: NDArray|None = None,
            flux_upper: NDArray|None = None,
            flux_mu: NDArray|None = None,
            flux_sigma : NDArray|None= None,
            z_mu: NDArray|None = None,
            z_sigma: NDArray|None = None,
            moc: MOC|None = None,
            cat_moc_order: int = 11,
            pad_moc_order: int = 13,
        ) -> None:
        """
        Create prior source catalogue, containing the properties of the sources that XID+ will fit.

        Trims the map to exclude any regions with no sources.
        The process varies on whether a MOC is supplied or not.

        Parameters
        ----------
        ra : np.ndarray
            Right Ascension (ICRF) of sources, in degrees
        dec : np.ndarray
            Declination (ICRF) of sources, in degrees.
        cat_name : str, optional
            Name of the input catalogue.
        src_id : np.ndarray, optional
            Unique ID of each source.
        flux_lower : np.ndarray, optional
            Lower flux limit of each source. Defaults to 0 mJy.
        flux_upper : np.ndarray, optional
            Upper flux limit of each source. Defaults to 1000 mJy.
        flux_mu : np.ndarray, optional
            Mean flux of each source. Used when modelling with non-uniform flux priors.
        flux_sigma : np.ndarray, optional
            Standard deviation on the flux of each source. Used when modelling with non-uniform
            flux priors.
        z_mu : np.ndarray, optional
            Median redshift of each source. Currently unused? SED?
        z_sigma : np.ndarray, optional
            Standard deviation on the redshift of each source.
        moc : pymoc.MOC, optional
            Pymoc MOC object covering the catalogue.
        cat_moc_order : int, optional
            HEALPix order of the MOC built from the catalogue. Ignored if ``moc`` is given.
            Defaults to 11.
        pad_moc_order : int, optional
            HEALPix order of padding ring around the MOC. Use -1 for no padding. Ignored if ``moc``
            is given. Defaults to 13.

        Raises
        ------
        ValueError
            If, for either `flux` or `z`, only one of `_mu` or `_sigma` is given.
        """
        # NOTE
        # Potential thigns to assert?
        # len ra = len dec
        # if ID, that they are unique, and that they have same length as ra
        # all others (bar cat_name and moc), that they are same length.
        # if either mu is given, respective sigma must be too.

        # XOR check; if mu is given, so must sigma, and vice versa.
        if (flux_mu is None) ^ (flux_sigma is None):
            raise ValueError("Must supply both `flux_mu` and `flux_sigma`, or neither.")

        if (z_mu is None) ^ (z_sigma is None):
            raise ValueError("Must supply both `z_mu` and `z_sigma`, or neither.")

        src_x, src_y = self.wcs.wcs_world2pix(ra, dec, 0)

        if moc is None:
            cat_moc = moc_routines.create_moc_from_cat(ra, dec,
                                                       order = cat_moc_order,
                                                       padding_order = pad_moc_order)
        else:
            cat_moc = moc

        self.src_x = src_x
        self.src_y = src_y
        self.src_ra = ra
        self.src_dec = dec
        self.nsrc = self.src_ra.size # Scope to put this as a property (and npix), though I think not needed
        self.cat_name = cat_name

        if src_id is None:
            src_id = np.arange(1, self.src_ra.size + 1)
        self.src_id = src_id

        if flux_lower is None:
            flux_lower = np.full((self.src_ra.size), 0.)

        if flux_upper is None:
            flux_upper = np.full((self.src_ra.size), 1000.)

        self.flux_lower = flux_lower
        self.flux_upper = flux_upper

        self.flux_mu = flux_mu
        self.flux_sigma = flux_sigma

        self.z_mu = z_mu
        self.z_sigma = z_sigma

        if hasattr(self, "moc"):
            self.moc = self.moc.intersection(cat_moc)
        else:
            self.moc = cat_moc

        # Feels weird to just do this always. Might make it optional
        if moc is not None:
            self.cut_prior()

    def set_prf(self, prf: NDArray, prf_x: NDArray, prf_y: NDArray, oversample_ratio) -> None:
        """
        Sets the point response function (PRF) array and its coordinate axes.

        The PRF must be a square array, with an odd side length.

        Parameters
        ----------
        prf : np.ndarray
            PRF array.
        prf_x : np.ndarray
            x-axis pixel coordinates of PRF grid.
        prf_y : np.ndarray
            y-axis pixel coordinates of PRF grid.

        Raises
        ------
        NotImplementedError
            If ``prf`` is not square, its peak is not in its central pixel, or if either ``prf_x``
            or ``prf_y`` are not evenly spaced in map pixels
        """
        # Force equal axes length.
        if prf.shape[0] != prf.shape[1]:
            raise NotImplementedError("PSF must have equal axis lengths.")

        # Check array is odd.
        if prf.shape[0] % 2 == 0:
            raise NotImplementedError("PSF array length but have odd length (to have a central pixel)")

        # TODO need to force peak = 1 since im now allowing oversampled prfs

        # NOTE: it would be possible to create the x and y axes ourselves, and just ask for the prf and the prf_pixscale.
        self.prf = prf
        self.prf_x = prf_x  # NOTE this is currently only used by legacy, so it should be removed evenetually
        self.prf_y = prf_y
        self.prf_oversample_ratio = oversample_ratio

    def set_bkg(self, mu: float, sigma: float) -> None:
        """
        Set a Gaussian prior on the background (B).

        XID+ assumes the background is normally distributed, i.e. ``B ~ N(mu, sigma^2)``.
        For consistency with the other Prior attributes, this has been split into ``bkg_mu`` and
        ``bkg_sigma``.

        Parameters
        ----------
        mu : float
            Mean of background prior.
        sigma : float
            Standard deviation of background prior.
        """
        self.bkg_mu = mu
        self.bkg_sigma = sigma

    def cut_map(self, expand_fwhm: bool = False) -> None:
        """
        Cut down prior map to within MOC.

        If ``expand_fwhm`` is True, adds a layer of padding of 1 FWHM around the MOC.

        Parameters
        ----------
        expand_fwhm : bool, optional
            If True, also includes map pixels that sit within one FWHM of the MOC.

        Raises
        ------
        RuntimeError
            If the MOC has not been set.
        ValueError
            If `fwhm` is None.
        """
        if not hasattr(self, "moc"):
            raise RuntimeError(
                "MOC has not been set. "
                "It must be set either at initialisation or in `set_catalogue` beforehand.")

        # Get mask of pixels with centres within the MOC
        ra, dec = self.wcs.wcs_pix2world(self.map_x, self.map_y, 0)
        keep_mask = np.array(moc_routines.check_in_moc(ra, dec, self.moc))

        if expand_fwhm:
            if self.fwhm is None:
                raise ValueError(
                    "Cannot expand by FWHM when FWHM is not set. "
                    "Must initialise Prior with valid `fwhm`.")

            all_pixel_coords = SkyCoord(ra = ra, dec = dec, unit = "deg")
            in_moc_pixel_coords = SkyCoord(ra = ra[keep_mask], dec = dec[keep_mask], unit = "deg")

            # First output of function is those indeces of the all_pixels_coords
            # that have an in_moc_pixel_coord within a FWHM
            idx_all, *_ = search_around_sky(all_pixel_coords, in_moc_pixel_coords, self.fwhm*arcsec)

            fwhm_mask = np.full(self.map_x.size, False)
            fwhm_mask[idx_all] = True

            # Union of those pixels in the moc, and those within a fwhm of an in_moc pix
            keep_mask = keep_mask | fwhm_mask

        self.map_x = self.map_x[keep_mask]
        self.map_y = self.map_y[keep_mask]
        self.map_flux = self.map_flux[keep_mask]
        self.map_noise = self.map_noise[keep_mask]
        self.npix = self.map_flux.size

    def cut_catalogue(self, expand_fwhm: bool = False) -> None:
        """
        Cut down prior catalogue to within MOC.

        If ``expand_fwhm`` is True, adds a layer of padding of 1 FWHM around every map pixel.

        Parameters
        ----------
        expand_fwhm : bool, optional
            If True, also includes sources that sit within one FWHM of a map pixel.

        Raises
        ------
        RuntimeError
            If either the catalogue or the MOC have not been set.
        ValueError
            If `fwhm` is None.
        """
        if not hasattr(self, "moc"):
            raise RuntimeError(
                "MOC has not been set. "
                "It must be set either at initialisation or in `set_catalogue` beforehand.")

        if not hasattr(self, "src_x"):
            raise RuntimeError(
                "Prior catalogue has not been set. "
                "Set it with `set_catalogue`.")

        # Get mask of sources within the MOC
        keep_mask = np.array(moc_routines.check_in_moc(self.src_ra, self.src_dec, self.moc))

        if expand_fwhm:
            if self.fwhm is None:
                raise ValueError(
                    "Cannot expand by FWHM when FWHM is not set. "
                    "Must initialise Prior with non-None `fwhm`.")

            all_source_coords = SkyCoord(self.src_ra, self.src_dec, unit = "deg")

            map_ra, map_dec = self.wcs.wcs_pix2world(self.map_x, self.map_y, 0)
            map_pixel_coords = SkyCoord(map_ra, map_dec, unit = "deg")

            idx_all, *_ = search_around_sky(all_source_coords, map_pixel_coords, self.fwhm*arcsec)

            fwhm_mask = np.full(self.src_ra.size, False)
            fwhm_mask[idx_all] = True

            keep_mask = keep_mask | fwhm_mask

        self.src_x = self.src_x[keep_mask]
        self.src_y = self.src_y[keep_mask]
        self.src_ra = self.src_ra[keep_mask]
        self.src_dec = self.src_dec[keep_mask]

        self.nsrc = self.src_ra.size

        self.src_id = self.src_id[keep_mask]

        self.flux_lower = self.flux_lower[keep_mask]
        self.flux_upper = self.flux_upper[keep_mask]

        # Technically the second part is redundant bc of the XOR check but meh
        if (self.flux_mu is not None) and (self.flux_sigma is not None):
            self.flux_mu = self.flux_mu[keep_mask]
            self.flux_sigma = self.flux_sigma[keep_mask]

        if (self.z_mu is not None) and (self.z_sigma is not None):
            self.z_mu = self.z_mu[keep_mask]
            self.z_sigma = self.z_sigma[keep_mask]

    def cut_prior(self, expand_fwhm: bool = False) -> None:
        """
        Cuts down prior map and catalogue to the prior MOC.

        If ``expand_fwhm`` is True, adds a layer of padding of 1 FWHM to the map, and an additional
        one (i.e. a FWHM from the padded map) to the catalogue.

        Parameters
        ----------
        expand_fwhm : bool, optional
            If True, also includes map pixels within one FWHM of the MOC, and sources within one
            FWHM of the expanded map.
        """
        self.cut_map(expand_fwhm)
        self.cut_catalogue(expand_fwhm)

    def cut_to_healpix(self,
                       order: int,
                       pixels: ArrayLike,
                       padding_order: int = 11,
                       expand_fwhm: bool = False,
                       ) -> None:
        """
        Cut down prior map and catalogue to a given HEALPix pixel(s), plus an optional padding.

        Replaces ``moc``, and calls cut_prior.

        Parameters
        ----------
        order : int
            HEALPix order of ``pixels``.
        pixels : array_like of int
            HEALPix pixel index (or indeces) of the tile(s) to cut to.
        padding_order : int, optional
            HEALPix order of the padding ring. Value of -1 sets no padding. Defaults to 11.
        expand_fwhm : bool, optional
            Whether to expand by a FWHM when cutting the prior. Defaults to False.
        """
        moc = moc_routines.create_moc_from_healpix(order, pixels, padding_order = padding_order)

        if hasattr(self, "moc"):
            self.moc = self.moc.intersection(moc)
        else:
            self.moc = moc

        self.cut_prior(expand_fwhm)

    def build_pix_grid(self, values: NDArray, fill: int|float, pad: int = 0) -> tuple[NDArray, int, int]:
        """
        Lays out a flattened list into a dense 2D pixel grid.

        Creates a (optionally padded) 2D grid, filled with ``fill``.
        For each map pixel position, replaces the value with the equivalent ``values``.

        Parameters
        ----------
        values : array_like
            Values to place into the grid, one per pixel in ``self.map_x``/``self.map_y``.
        fill : int or float
            Value the grid is initialised to. Pixels not covered by ``self.map_x``/``self.map_y``
            will keep their ``fill`` value.
        pad : int, optional
            Extra margin, in map pixels, to add to each side of the grid. Default is 0 (i.e. no
            padding)

        Returns
        -------
        grid :np.ndarray
            Dense 2D grid
        x_origin : int
            Map x-coordinate corresponding to column 0 of ``grid``.
        y_origin : int
            Map y-coordinate corresponding to row 0 of ``grid``.
        """
        x_origin = np.min(self.map_x) - pad
        y_origin = np.min(self.map_y) - pad

        shape = (np.max(self.map_y) - y_origin + pad + 1,
                    np.max(self.map_x) - x_origin + pad + 1)

        grid = np.full(shape, fill, dtype = np.result_type(values, fill))

        grid[self.map_y - y_origin, self.map_x - x_origin] = values

        return grid, x_origin, y_origin

    def compute_upper_lims(self, window_size = 5) -> None:
        """
        Estimate an upper flux limit for each source from the map and prior background.

        For each source whose central map pixel exists (i.e. not masked, and lies within the kept
        map), sets the upper limit (``flux_upper``) to ``max(D) + |bkg_mu| + 2 * bkg_sigma``, where
        D is the set of map pixel values in a ``window_size`` x ``window_size`` box centred on the
        source's pixel.
        Sources whose central pixel is missing keep their original ``self.flux_upper``.

        To account for sources that don't sit exactly on the centre of a pixel, normalises by the
        source's max PRF response (i.e. the max of ``amat_data``).

        Requires the pointing matrix to be computed beforehand

        Parameters
        ----------
        window_size : int, optional
            Side length, in map pixels, of the box over which the maximum pixel is computed.
            Defaults to a 5x5 window.

        Raises
        ------
        RuntimeError
            If either the catalogue, background, or pointing matrix have not been set/computed.
        """
        # TODO: Instead of a simple pixel padding, might want to consider any pixel within a HWHM
        # or similar. Though this would break if a source's position was particularly innacurate,
        # e.g. from astronometry or such, though that is probably a different problem altogether.

        # TODO: Should probably enforce an odd window size. Then again it seems like I may just
        # remove the window and use fwhm instead?

        if not hasattr(self, "src_x"):
            raise RuntimeError(
                "Prior catalogue has not been set. "
                "Call `set_catalogue` before `compute_upper_lims`.")

        if not hasattr(self, "bkg_mu"):
            raise RuntimeError(
                "Prior background has not been set. "
                "Call `set_bkg` before `compute_upper_lims`.")

        if not hasattr(self, "amat_data"):
            raise RuntimeError(
                "Pointing matrix has not been computed. "
                "Call `compute_pointing_matrix` before `compute_upper_lims`.")

        bkg_term = np.abs(self.bkg_mu) + 2 * self.bkg_sigma

        # Build image grid, where value_grid[y,x] is the value of that pixel
        value_grid, x_origin, y_origin = self.build_pix_grid(self.map_flux, fill = -np.inf)
        grid_height, grid_width = value_grid.shape

        # Get source pixel position (integer, not sub-pix), relative to grid origin
        src_x = (np.rint(self.src_x) - x_origin).astype(int)
        src_y = (np.rint(self.src_y) - y_origin).astype(int)

        # Check that the source's pixel exists within the bounds of the map, and that it is not missing
        within_grid = (src_x >= 0) & (src_x < grid_width) & (src_y >= 0) & (src_y < grid_height)

        has_centre_pix = np.full(self.nsrc, False)
        has_centre_pix[within_grid] = np.isfinite(value_grid[src_y[within_grid], src_x[within_grid]])

        # For every pixel, find the maximum in a 5x5 window centred on it
        max_grid = maximum_filter(value_grid, size = window_size)

        max_vals = np.full(self.nsrc, -np.inf)
        max_vals[within_grid] = max_grid[src_y[within_grid], src_x[within_grid]]

        # For each source, find the pixel it most contributes to. A source in the corner of a pixel
        # would have its flux split amongst neighbouring pixels
        max_prf_response = np.zeros(self.nsrc)
        np.maximum.at(max_prf_response, self.amat_col, self.amat_data)

        # For all sources who have a flux value at their pixel and have a significant PRF
        # contribution, update their upper flux limits
        update_mask = has_centre_pix & (max_prf_response > 0)

        self.flux_upper[update_mask] = max_vals[update_mask]/max_prf_response[update_mask] + bkg_term

    def compute_pointing_matrix(self,
                                thresh: float|None = 1e-3,
                                chunk: int = 5000,
                                subpix: bool = True,
                                ) -> None:
        """
        Compute sparse pointing matrix.

        For each source, bilinearly interpolate the PRF, keeping pixels where the beam strength
        is at least ``thresh`` times the PRF peak strength.
        Results are stored in ``amat_data``/``amat_row``/``amat_col``, where source
        ``amat_col[i]`` with flux F contributes ``amat_data[i] * F`` to map pixel ``amat_row[i]``.
        ``amat_col`` and ``amat_row`` index based on the catalogue (e.g. ``src_x``) and map pixel
        lists (e.g. ``map_x``) respectively.

        The PRF may be oversampled relative to the map, with ``prf_oversample_ratio`` samples per
        map pixel (see ``set_prf``).

        Before interpolating, the PRF is cut to one pixel beyond the furthest kept point. If the
        PRF strength is still at or above the threshold at the edge of the PRF array, it is
        treated as zero beyond its array (i.e. padded with a ring of zeroes before interpolating).

        Parameters
        ----------
        thresh : float or None, optional
            Fraction of the PRF peak at or above which a pixel is kept, in the range [0, 1]. A
            value of None keeps every non-zero contribution from the whole PRF array, including
            negative values. Defaults to 1e-3.
        chunk : int, optional
            How many sources are processed per batch. For sufficiently large values (>1,000)
            runtime is independent of it. Too low or too high values may cause performance loss
            from Python overheads and memory issues respectively. Defaults to 5,000.
        subpix : bool, optional
            Whether to use the subpixel position of each source. If False, sources are treated as
            sitting at the exact centre of their pixel, as in simple map makers (e.g. SIDES).
            Defaults to True.

        Raises
        ------
        RuntimeError
            If either the catalogue or the PRF have not been set.
        ValueError
            If ``thresh`` is neither within [0, 1] nor None, or if there are no sources close
            enough to contribute to the map.

        Warns
        -----
        UserWarning
            If the PRF array ends before the beam drops below ``thresh`` (for ``thresh`` > 0), or
            if some sources lie too far outside the map to contribute to it.
        """
        if not hasattr(self, "src_x"):
            raise RuntimeError(
                "Prior catalogue has not been set. Set with `set_catalogue` beforehand.")

        if not hasattr(self, "prf"):
            raise RuntimeError(
                "PRF has not been set. Set with `set_prf` beforehand.")

        if thresh is not None and not 0 <= thresh <= 1:
            raise ValueError(f"`thresh` must either be within [0, 1] or None, got {thresh}.")

        #####
        # Trim down the PRF
        #####
        # Since we allow oversampling, there are now two pixel units: map and PRF pixels.
        # `keep_radius`, `trim_radius`, and `array_radius` are Chebyshev radii in PRF pixels.
        # `window_radius` and `offset` are in map pixels.
        # `r` converts between the two.

        prf = self.prf
        r = self.prf_oversample_ratio

        # Get centre of the PRF, forced from `set_prf` to be the centre of an odd-sized square.
        # `array_radius` is the half-width of the array
        centre_iy, centre_ix = prf.shape[0] // 2, prf.shape[1] // 2
        array_radius = min(centre_ix, centre_iy)

        # Get threshold value, relative to the PRF max
        if thresh is None:
            cut = None
        else:
            cut = prf.max() * thresh

        # Chebyshev distance of every PRF pixel from its centre. Chebyshev treats diagonals as same
        # distance as orthogonal (i.e. all 8 neighbours of a pixel are the same distance away).
        cell_iy, cell_ix = np.indices(prf.shape)
        cell_radius = np.maximum(np.abs(cell_iy - centre_iy), np.abs(cell_ix - centre_ix))

        # Furthest distance between a PRF point above the threshold, and the centre.
        # If `thresh` is None, use the entire PRF.
        if cut is None:
            keep_radius = array_radius
        else:
            keep_radius = int(cell_radius[prf >= cut].max())

        # Since we are doing bilinear interpolation between the pixels, there needs to be one more
        # pixel beyond the threshold, as it needs all four pixels to be populated.
        trim_radius = keep_radius + 1

        # Ensure the supplied PRF array is big enough to do the bilinear interpolation.
        # If not, pads with a ring of zeroes.
        if trim_radius <= array_radius:
            prf = prf[centre_iy - trim_radius: centre_iy + trim_radius + 1,
                      centre_ix - trim_radius: centre_ix + trim_radius + 1]
        else:
            # No spurious warning if doing whole array on purpose.
            if thresh is not None and thresh > 0:
                warnings.warn("PRF array runs out before `thresh` reached. "
                              "Treating as zero beyond defined array. "
                              "Fix by either supplying a larger array or raising `thresh`.")
            prf = np.pad(prf, 1)

        # Copy onto one contiguous array in memory, faster lookup for slicing/interpolation.
        prf = np.ascontiguousarray(prf)

        #####
        # Setup window of map pixels to evaluate
        #####

        # Smallest radius, in map pixels, covering the trimmed PRF for any subpixel position
        window_radius = int(np.floor(trim_radius / r + 0.5))
        window_nx = window_ny = 2 * window_radius + 1

        # Lookup table:
        # Map pixel [y, x] -> index into the map pixel lists. Set to -1 if not in the tile.
        # Padding by a full window allows for any source whose footprint overlaps with the map at
        # any point to still be included, and is needed for `sliding_window_view`.
        index_grid, x_origin, y_origin = self.build_pix_grid(np.arange(self.npix), -1, window_nx)
        grid_height, grid_width = index_grid.shape

        # `sliding_window_view` is just some fancy slicing, and faster than the alternative.
        # `windows[j, i]` is a read-only view of the (`window_ny`, `window_nx`) block of
        # `index_grid` whose top left corner is at [j, i]. Since it's a view (i.e. no copies), it's
        # cheap. Windows only exist where a full window exists, hence the previous padding.
        windows = sliding_window_view(index_grid, (window_ny, window_nx))

        # Map pixel offset of each row/col from the source's central pixel
        offset = np.arange(window_nx) - window_radius

        #####
        # Source positions
        #####

        # Each window is centred on the source's full (i.e. rounded) pixel. `sub_x/y` is the
        # subpixel remainder.
        src_xi = np.rint(self.src_x).astype(int)
        src_yi = np.rint(self.src_y).astype(int)

        if subpix:
            sub_x = self.src_x - src_xi
            sub_y = self.src_y - src_yi
        else:
            sub_x = np.zeros(self.nsrc)
            sub_y = np.zeros(self.nsrc)

        # Transform from central position to corner position (to match how the windows are indexed)
        corner_x = src_xi - window_radius - x_origin
        corner_y = src_yi - window_radius - y_origin

        # Account for sources whose window doesn't fit on the grid. Since the grid is padded by a
        # whole window length, those sources are too far away to meaningfully contribute (i.e.
        # accounting for `thresh`) to any map pixel.
        # Without this, numpy indexing would wrap around.
        on_grid = ((corner_x >= 0) & (corner_x + window_nx <= grid_width)
                   & (corner_y >= 0) & (corner_y + window_ny <= grid_height))

        if np.any(~on_grid):
            warnings.warn(
                f"{np.sum(~on_grid)} sources dropped from the pointing matrix. They lie too far "
                f"outside the map for their beam (down to {thresh = }) to reach any map pixel")

        src_idx = np.flatnonzero(on_grid)

        if src_idx.size == 0:
            raise ValueError(
                "There are no sources that lie close enough to the map to contribute. "
                "There may be a coordinate or catalogue problem")

        #####
        # Batched bilinear interpolation
        #####

        amat_row = []
        amat_col = []
        amat_data = []

        for lo in range(0, src_idx.size, chunk):
            batch = src_idx[lo:lo + chunk]

            # Sample positions (in PRF samples) of every window pixel, shape (batch, window_y, window_x).
            sample_x = trim_radius + (offset[None, :] - sub_x[batch][:, None]) * r
            sample_y = trim_radius + (offset[None, :] - sub_y[batch][:, None]) * r

            sample_x = np.broadcast_to(sample_x[:, None, :], (batch.size, window_ny, window_nx))
            sample_y = np.broadcast_to(sample_y[:, :, None], (batch.size, window_ny, window_nx))

            # Bilinear interpolation. Samples outside the PRF are 0.
            footprint = map_coordinates(prf, [sample_y, sample_x], order = 1,
                                        mode = "constant", cval = 0.)

            # Map pixel index for every window position. -1 where there is no map pixel.
            window = windows[corner_y[batch], corner_x[batch]]

            # For `thresh` = None, keeps every non-zero contribution, including negative
            # PRF values from e.g. filtered beam. Otherwise, keep pixels at or above the threshold
            # cut, removing the padded zeroes if needed.
            if cut is None:
                keep = (footprint != 0) & (window >= 0)
            else:
                keep = (footprint >= cut) & (footprint > 0) & (window >= 0)

            # Boolean indexing flattens in C order (source, y, x).
            # All of one source's entries are therefore contiguous, so can just use np.repeat
            counts = keep.sum(axis=(1, 2))

            amat_data.append(footprint[keep])           # PRF strength
            amat_row.append(window[keep])               # Map pixel index
            amat_col.append(np.repeat(batch, counts))   # Source index

        self.amat_data = np.concatenate(amat_data)
        self.amat_row = np.concatenate(amat_row)
        self.amat_col = np.concatenate(amat_col)

    def _compute_pointing_matrix_original(self, subpix: bool = True):
        """
        Legacy copy of the original version, kept for speed comparisons only.
        `griddata` rebuilds the grid every time, and triangulates rather than using bilinear
        interpolation.
        Threshold is relative to the brightest pixel it contributes to, rather than using the peak
        directly.
        Editted to optionally allow for subpix precision.
        """
        from scipy import interpolate
        paxis1, paxis2 = self.prf.shape

        amat_row = np.array([], dtype=int)
        amat_col = np.array([], dtype=int)
        amat_data = np.array([])

        for s in range(self.nsrc):
            if subpix:
                src_x = self.src_x[s]
                src_y = self.src_y[s]
            else:
                src_x = np.rint(self.src_x[s])
                src_y = np.rint(self.src_y[s])

            dx = -src_x + self.prf_x[paxis1 // 2] + self.map_x
            dy = -src_y + self.prf_y[paxis2 // 2] + self.map_y

            prf_x = self.prf_x
            prf_y = self.prf_y

            good = (dx >= 0) & (dx < self.prf_x[paxis1 - 1]) & (dy >= 0) & (dy < self.prf_y[paxis2 - 1])
            ngood = good.sum()
            bad = np.asarray(good) == False
            nbad = bad.sum()
            ipx2, ipy2 = np.meshgrid(prf_x, prf_y)
            atemp = interpolate.griddata((ipx2.ravel(), ipy2.ravel()),
                                         self.prf.ravel(),
                                         (dx[good], dy[good]),
                                         method = "linear")

            if atemp.size > 0:
                keep = atemp > np.max(atemp)/1e3

                amat_data = np.append(amat_data, atemp[keep])
                amat_row = np.append(amat_row, np.arange(self.npix, dtype = int)[good][keep])
                amat_col = np.append(amat_col, np.full(keep.sum(), s))

        self.amat_row = amat_row
        self.amat_col = amat_col
        self.amat_data = amat_data

    def _compute_pointing_matrix_v2(self, subpix: bool = True):
        """
        Legacy copy of the first improved version (i.e. v2).
        Moved from `griddata` to `RegularGridInterpolator` i.e. bilinear.
        Editted to optionally allow for subpix precision.
        """
        from scipy.interpolate import RegularGridInterpolator

        paxis1, paxis2 = self.prf.shape

        amat_row = []
        amat_col = []
        amat_data = []

        for s in range(self.nsrc):
            if subpix:
                src_x = self.src_x[s]
                src_y = self.src_y[s]
            else:
                src_x = np.rint(self.src_x[s])
                src_y = np.rint(self.src_y[s])

            dx = -src_x + self.prf_x[paxis1 // 2] + self.map_x
            dy = -src_y + self.prf_y[paxis2 // 2] + self.map_y

            prf_x = self.prf_x
            prf_y = self.prf_y

            good = (dx >= 0) & (dx < self.prf_x[paxis1 - 1]) & (dy >= 0) & (dy < self.prf_y[paxis2 - 1])

            rgi = RegularGridInterpolator(
                    (prf_y, prf_x),
                    self.prf,
                    method = "linear",
                    bounds_error = False,
                    fill_value = 0.
                    )

            atemp = rgi(np.column_stack([dy[good], dx[good]]))

            if atemp.size > 0:
                keep = atemp > np.max(atemp)/1e3

                amat_data.append(atemp[keep])
                amat_row.append(np.arange(self.npix, dtype = int)[good][keep])
                amat_col.append(np.full(keep.sum(), s)) #

        self.amat_data = np.concatenate(amat_data)
        self.amat_row = np.concatenate(amat_row)
        self.amat_col = np.concatenate(amat_col)

    def _compute_pointing_matrix_v3(self, pad=2):
        """
        Legacy version of v3, kept only for speed comparisons.

        Originally, moved the RGI grid builder outside, by forcing no subpix.
        It also moved from evaluating the entire map, to evaluating only a window of it.

        If this had subpix, it would basically be the modern version modulo a few smallish tweaks,
        like the interpolator, the threshold, batching vs per source, and oversampling.

        ------
        Compute the sparse pointing matrix.

        Equivalent to ``compute_pointing_matrix_v2`` but restricted to a fixed window around
        each source rather than scanning the whole map, and with the PRF interpolation hoisted
        out of the source loop entirely.

        Because source positions are quantised to the pixel grid via ``np.rint``, the PRF is
        sampled at identical offsets for every source, so the interpolation is done once for
        the whole catalogue. The per-source work is then a strided slice into a lookup grid.

        Results are stored in ``self.amat_data`` / ``self.amat_row`` / ``self.amat_col``, where
        rows index into the cut-down map pixel list (``self.map_x`` etc., length ``self.npix``)
        and columns index into the catalogue (``self.src_x`` etc., length ``self.nsrc``).

        Args:
            pad:
                Extra margin, in map pixels, added to each side of the window. Guards against
                off-by-one effects from the sub-pixel offset of the PRF centre. The default of
                2 is comfortable; raising it only costs a little wasted work.
        """
        from scipy.interpolate import RegularGridInterpolator

        paxis1, paxis2 = self.prf.shape
        centre1 = paxis1 // 2
        centre2 = paxis2 // 2

        prf_x = np.asarray(self.prf_x, dtype=float)
        prf_y = np.asarray(self.prf_y, dtype=float)

        # ------------------------------------------------------------------
        # Window size, in map pixels, guaranteed to cover the PRF footprint.
        # ------------------------------------------------------------------
        nwx = int(np.ceil(prf_x[-1] - prf_x[0])) + 1 + 2 * pad
        nwy = int(np.ceil(prf_y[-1] - prf_y[0])) + 1 + 2 * pad

        # ------------------------------------------------------------------
        # Lookup grid: map pixel (y, x) -> row index into the cut-down pixel
        # list, or -1 where that pixel is not in the tile (masked / outside
        # the MOC). Padded by a full window on every side so that no slice
        # taken below can run off the edge.
        # ------------------------------------------------------------------
        map_xi = np.rint(self.map_x).astype(np.int64)
        map_yi = np.rint(self.map_y).astype(np.int64)

        x_min, y_min = map_xi.min(), map_yi.min()

        grid_w = (map_xi.max() - x_min) + 1 + 2 * nwx
        grid_h = (map_yi.max() - y_min) + 1 + 2 * nwy

        index_grid = np.full((grid_h, grid_w), -1, dtype=np.int64)
        index_grid[map_yi - y_min + nwy, map_xi - x_min + nwx] = np.arange(self.npix)

        # ------------------------------------------------------------------
        # Source-independent PRF footprint.
        #
        # For a source at integer pixel position sxi, the window starts at
        # map pixel  x_start = sxi - floor(prf_x[centre1]) - pad,  so
        #
        #   dx = -sxi + prf_x[centre1] + (x_start + arange(nwx))
        #      = arange(nwx) - floor(prf_x[centre1]) + prf_x[centre1] - pad
        #
        # i.e. sxi cancels and dx is the same for every source.
        # ------------------------------------------------------------------
        cx, cy = prf_x[centre1], prf_y[centre2]
        fx, fy = int(np.floor(cx)), int(np.floor(cy))

        dx = np.arange(nwx) - fx + cx - pad
        dy = np.arange(nwy) - fy + cy - pad
        dxx, dyy = np.meshgrid(dx, dy)

        # Same bounds test as v2, but evaluated once rather than per source.
        in_prf = (dxx >= 0) & (dxx < prf_x[-1]) & (dyy >= 0) & (dyy < prf_y[-1])

        rgi = RegularGridInterpolator(
            (prf_y, prf_x),
            self.prf,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )

        footprint = np.zeros((nwy, nwx), dtype=float)
        footprint[in_prf] = rgi(np.column_stack([dyy[in_prf], dxx[in_prf]]))

        # ------------------------------------------------------------------
        # Per-source window origins in grid coordinates.
        # ------------------------------------------------------------------
        src_xi = np.rint(self.src_x).astype(np.int64)
        src_yi = np.rint(self.src_y).astype(np.int64)

        gx0 = src_xi - fx - pad - x_min + nwx
        gy0 = src_yi - fy - pad - y_min + nwy

        # Sources whose window would fall outside the padded grid entirely.
        # With a catalogue cut to the map's MOC this should never fire, but a
        # negative start would silently wrap under numpy indexing, so guard it.
        on_grid = (gx0 >= 0) & (gx0 + nwx <= grid_w) & (gy0 >= 0) & (gy0 + nwy <= grid_h)

        amat_row = []
        amat_col = []
        amat_data = []

        for s in np.flatnonzero(on_grid):
            window = index_grid[gy0[s]:gy0[s] + nwy, gx0[s]:gx0[s] + nwx]

            # In the PRF's support, and a pixel that actually exists in the tile.
            good = in_prf & (window >= 0)
            if not good.any():
                continue

            atemp = footprint[good]

            # Threshold is per source, over the pixels that source actually has,
            # matching v2. An edge source missing its brightest pixel therefore
            # gets a correspondingly lower threshold.
            keep = atemp > atemp.max() / 1e3
            if not keep.any():
                continue

            amat_data.append(atemp[keep])
            amat_row.append(window[good][keep])
            amat_col.append(np.full(keep.sum(), s, dtype=np.int64))

        if amat_data:
            self.amat_data = np.concatenate(amat_data)
            self.amat_row = np.concatenate(amat_row).astype(np.int64)
            self.amat_col = np.concatenate(amat_col).astype(np.int64)
        else:
            self.amat_data = np.array([], dtype=float)
            self.amat_row = np.array([], dtype=np.int64)
            self.amat_col = np.array([], dtype=np.int64)

    def _compute_upper_lims_original(self):
        """
        Original version of upper limti calculation.
        Requires pointing matrix to be computed
        """
        self.prior_flux_upper = np.full((self.nsrc), 1000.0)
        for i in range(0, self.nsrc):
            ind = self.amat_col == i
            if np.sum(ind) > 0:
                # self.prior_flux_upper[i] = np.max(self.map_flux[self.amat_row[ind]]) + (np.abs(self.bkg[0]) + 2 * self.bkg[1])
                self.prior_flux_upper[i] = np.max(self.map_flux[self.amat_row[ind]]) + (np.abs(self.bkg_mu) + 2 * self.bkg_sigma)

    def _compute_upper_lims_v2(self):
        """
        Updated version of upper limit calculation.

        Much faster than original, but still looks over the entire area a source contributes to.
        Still needs
        """
        self.prior_flux_upper = np.full(self.nsrc, -np.inf)

        # bkg_term = np.abs(self.bkg[0]) + 2 * self.bkg[1]
        bkg_term = np.abs(self.bkg_mu) + 2 * self.bkg_sigma

        values = self.map_flux[self.amat_row]

        # grouped max
        np.maximum.at(self.prior_flux_upper, self.amat_col, values)

        # remove -inf for empty sources
        empty = ~np.isfinite(self.prior_flux_upper)
        self.prior_flux_upper[empty] = 1000.0

        self.prior_flux_upper[~empty] += bkg_term