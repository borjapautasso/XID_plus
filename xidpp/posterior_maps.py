from xidpp.prior import Prior
from xidpp.posterior import Posterior
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.stats import norm


def median_predicted_map(prior: Prior, posterior: Posterior):
    pointing_matrix = csr_array((prior.amat_data, (prior.amat_row, prior.amat_col)),
                                shape = (prior.npix, prior.nsrc))

    src_f = np.median(posterior.merge_chains("src_f"), axis = 0) # (nsrc,)
    bkg = np.median(posterior.merge_chains("bkg"))

    return src_f @ pointing_matrix.T + bkg


def replicated_maps(prior: Prior, posterior: Posterior):
    # TODO: Chunking
    # Currently will struggle with posteriors with many many samples
    pointing_matrix = csr_array((prior.amat_data, (prior.amat_row, prior.amat_col)),
                                shape = (prior.npix, prior.nsrc))

    src_f = posterior.merge_chains("src_f") # (ndraws, nsrc); (ndraws, npix) after pointing matrix
    bkg = posterior.merge_chains("bkg")[:, None] # (ndraws, 1)
    sigma_conf = posterior.merge_chains("sigma_conf")[:, None] # (ndraws, 1)

    sigma_total = np.sqrt(prior.map_noise**2 + sigma_conf**2)

    return src_f @ pointing_matrix.T + bkg + np.random.normal(0, sigma_total) 


def bayesian_pvals(obs_map, rep_maps):
    return np.mean(rep_maps < obs_map, axis = 0)


def bayesian_pvals_sigma(obs_map, rep_maps):
    pvals = bayesian_pvals(obs_map, rep_maps)
    return np.clip(norm.ppf(pvals), -6, 6)