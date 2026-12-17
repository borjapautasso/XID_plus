import jax
import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from xidpp.prior import Prior
from xidpp.posterior import Posterior
import numpy as np
from numpy.typing import NDArray
from numpy.random import Generator
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections.abc import Sequence

##### Sampler Classes
# Flux Samplers
@dataclass(frozen = True, kw_only = True)
class FluxSampler(ABC):
    """Base class for source flux priors."""
    log: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.log, bool):
            raise TypeError(f"`log` must be a bool. {self.log = }")

    @abstractmethod
    def __call__(self, prior: Prior) -> jax.Array:
        """Sample a flux for every source."""

    def _bounds(self, prior: Prior) -> tuple[NDArray, NDArray]:
        """Return lower and upper flux limits for each source."""

        if np.any(prior.flux_upper <= prior.flux_lower):
            raise ValueError(
                "`flux_upper` is at or below `flux_lower` for some sources. "
                "Check `compute_upper_lims`."
            )

        if self.log:
            if np.any(prior.flux_lower <= 0):
                raise ValueError(
                    "Sampling in log space requires `flux_lower` > 0 for every source. "
                    "Pass a higher `flux_lower` to `set_catalogue`."
                )

            return np.log(prior.flux_lower), np.log(prior.flux_upper)

        return prior.flux_lower, prior.flux_upper

    def _gaussian_params(self, prior: Prior) -> tuple[NDArray, NDArray]:
        """Return Gaussian flux parameters for each source."""
        if prior.flux_mu is None or prior.flux_sigma is None:
            raise RuntimeError(
                "Prior has no flux information. "
                "Set `flux_mu` and `flux_sigma` in `set_catalogue`."
            )

        if self.log:
            if np.any(prior.flux_mu <= 0):
                raise ValueError(
                    "Sampling in log space requires `flux_mu` > 0 for every source. "
                    "Pass a higher `flux_mu` to `set_catalogue`."
                )
            log_mu = np.log(prior.flux_mu)
            log_sigma = np.sqrt(np.log1p((prior.flux_sigma / prior.flux_mu)**2))

            return log_mu, log_sigma

        return prior.flux_mu, prior.flux_sigma

    def _sample_flux(self, d: dist.Distribution) -> jax.Array:
        """Sample source fluxes for the given distribution."""
        if self.log:
            log_src_f = numpyro.sample("log_src_f", d)
            return jnp.asarray(numpyro.deterministic("src_f", jnp.exp(log_src_f)))

        return jnp.asarray(numpyro.sample("src_f", d))


@dataclass(frozen = True, kw_only = True)
class UniformFlux(FluxSampler):
    """
    Uniform flux prior, truncated to within ``flux_lower`` and ``flux_upper``.
    """

    def __call__(self, prior: Prior) -> jax.Array:
        lower, upper = self._bounds(prior)

        with numpyro.plate("nsrc", prior.nsrc):
            return self._sample_flux(dist.Uniform(lower, upper))


@dataclass(frozen = True, kw_only = True)
class GaussianFlux(FluxSampler):
    """
    Gaussian flux prior centred on ``flux_mu``, with width of ``flux_sigma`` * ``width``,
    truncated to within ``flux_lower`` and ``flux_upper``.
    """
    width: float = 1.

    def __post_init__(self) -> None:
        super().__post_init__()

        if not np.isfinite(self.width) or self.width <= 0:
            raise ValueError(f"`width` must be a positive, finite number. {self.width = }")

    def __call__(self, prior: Prior) -> jax.Array:
        mu, sigma = self._gaussian_params(prior)
        lower, upper = self._bounds(prior)

        with numpyro.plate("nsrc", prior.nsrc):
            return self._sample_flux(dist.TruncatedNormal(mu, sigma * self.width,
                                                          low = lower, high = upper))


# Noise Models
@dataclass(frozen = True, kw_only = True)
class NoiseModel(ABC):
    """Base class for map noise models."""
    conf_scale: float = 0.5

    def __post_init__(self) -> None:
        if not np.isfinite(self.conf_scale) or self.conf_scale <= 0:
            raise ValueError(f"`conf_scale` must be a positive, finite number. {self.conf_scale = }")

    def __call__(self, prior: Prior, model_map: jax.Array) -> None:
        """Sample `sigma_conf` and add the map log likelihood to the model."""
        sigma_conf = jnp.asarray(numpyro.sample("sigma_conf", dist.HalfCauchy(self.conf_scale)))
        numpyro.factor("log_like", self.log_likelihood(prior, model_map, sigma_conf))

    @abstractmethod
    def log_likelihood(self,
                       prior: Prior,
                       model_map: jax.Array,
                       sigma_conf: jax.Array) -> jax.Array:
        """Log likelihood of the observed map given `model_map`."""

    @abstractmethod
    def sample_noise(self,
                     prior: Prior,
                     posterior: Posterior,
                     rng: Generator) -> NDArray:
        """Draw one noise realisation per posterior draw."""


@dataclass(frozen = True, kw_only = True)
class GaussianNoise(NoiseModel):
    """
    Uncorrelated Gaussian noise.

    Each pixel has variance of ``map_noise**2 + sigma_conf**2``
    """

    def log_likelihood(self,
                       prior: Prior,
                       model_map: jax.Array,
                       sigma_conf: jax.Array) -> jax.Array:
        """
        Log likelihood of the observed map given `model_map`.

        Drops any constant terms as they are differentiated away.
        """
        noise_ratio = sigma_conf / prior.map_noise
        residual = prior.map_flux - model_map
        sigma_tot = jnp.sqrt(prior.map_noise**2 + sigma_conf**2)

        return -0.5 * jnp.sum(jnp.log1p(noise_ratio**2) + (residual/sigma_tot)**2)

    def sample_noise(self,
                     prior: Prior,
                     posterior: Posterior,
                     rng: Generator) -> NDArray:
        sigma_conf = posterior.merge_chains("sigma_conf")[:, None]
        sigma_tot = np.sqrt(prior.map_noise**2 + sigma_conf**2)

        return rng.normal(0., sigma_tot)

# a theoretical future correlated noise model
# class LowRankSomething(NoiseModel):


# Background Models
@dataclass(frozen = True, kw_only = True)
class Background(ABC):
    """Base class for backgrounds (any map component other than the sources)."""

    @abstractmethod
    def __call__(self, prior: Prior) -> jax.Array:
        """Sample the background's parameters and return its contribution to the model map."""

    @abstractmethod
    def predict(self, prior: Prior, posterior: Posterior) -> NDArray:
        """Contirbution for each posterior draw"""


@dataclass(frozen = True, kw_only = True)
class ConstantBackground(Background):
    """
    Uniform background accross entire map.

    Drawn from a Gaussian prior of mean `bkg_mu` and width `bkg_sigma`, set within the Prior.
    """
    def __call__(self, prior: Prior) -> jax.Array:
        if not hasattr(prior, "bkg_mu"):
            raise RuntimeError("Prior background has not been set. Call `set_bkg` beforehand.")

        return jnp.asarray(numpyro.sample("bkg", dist.Normal(prior.bkg_mu, prior.bkg_sigma)))

    def predict(self, prior: Prior, posterior: Posterior) -> NDArray:
        return posterior.merge_chains("bkg")[:, None]

# Theoretical future cirrus/other foreground model
# class CirrusForeground(Background):

##### Fitting Methods
def jax_sparse_matmul(prior: Prior, src_f: jax.Array) -> jax.Array:
    """
    Sparse matrix multiplication of the pointing matrix with the source fluxes.

    Returns the flux contributed by all sources to each map pixel.
    Single band version of the original sp_matmul, and already within jax!
    """
    return jax.ops.segment_sum(prior.amat_data * src_f[prior.amat_col],
                               prior.amat_row,
                               prior.npix)


def xid_model(prior: Prior,
              *,
              flux_sampler: FluxSampler,
              backgrounds: Sequence[Background],
              noise_model: NoiseModel,
              ) -> None:
    """
    Numpyro model for XID+: source map plus backgrounds, scored by the chosen noise model.
    """
    model_map = jax_sparse_matmul(prior, flux_sampler(prior))

    for background in backgrounds:
        model_map = model_map + background(prior)

    noise_model(prior, model_map)


def fit(prior: Prior,
        *,
        flux_sampler: FluxSampler,
        backgrounds: Background|Sequence[Background],
        noise_model: NoiseModel,
        num_warmup: int = 1000,
        num_samples: int = 1000,
        num_chains: int = 4,
        chain_method: str = "sequential",
        seed: int = 0,
        progress_bar: bool = True,
        extra_fields: tuple[str, ...] = (),
        ) -> Posterior:
    """
    Fit the source fluxes, backgrounds, and noise of a single map with NUTS.
    """
    if not hasattr(prior, "amat_data"):
        raise RuntimeError("Pointing matrix has not been computed. "
                           "Call `compute_pointing_matrix` beforehand.")

    if isinstance(backgrounds, Background):
        backgrounds = (backgrounds, )
    else:
        backgrounds = tuple(backgrounds)

    for bkg in backgrounds:
        if not isinstance(bkg, Background):
            raise TypeError("`backgrounds` must be a Background or a sequence of them.")

    nuts_kernel = NUTS(xid_model, init_strategy = numpyro.infer.init_to_median(num_samples = 100))
    rng_key = jax.random.PRNGKey(seed)
    mcmc_settings = dict(num_warmup = num_warmup,
                         num_samples = num_samples,
                         num_chains = num_chains,
                         chain_method = chain_method,
                         seed = seed)

    mcmc = MCMC(nuts_kernel,
                num_warmup = num_warmup,
                num_samples = num_samples,
                num_chains = num_chains,
                chain_method = chain_method,
                progress_bar = progress_bar)

    mcmc.run(rng_key,
             prior,
             flux_sampler = flux_sampler,
             backgrounds = backgrounds,
             noise_model = noise_model,
             extra_fields = extra_fields)

    return Posterior.from_numpyro(mcmc,
                                  prior,
                                  flux_sampler = flux_sampler,
                                  backgrounds = backgrounds,
                                  noise_model = noise_model,
                                  mcmc_settings = mcmc_settings)