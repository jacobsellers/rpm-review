import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

# import xarray as xr
import seaborn as sns
from scipy import stats as st
import sys

sys.path.insert(1, "../jacob_pymc")
import rpfunctions as rp


def get_theta2(
    mu_g0,
    mu_h0,
    sigma_g0,
    sigma_h0,
    beta_g0,
    beta_h0,
    alpha0,
    delta_mu_g0,
    delta_mu_h0,
    delta_sigma_g0,
    delta_sigma_h0,
    delta_beta_g0,
    delta_beta_h0,
    time,
    congr,
    x,
    sub_idx,
):
    # estimate theta - need time and congruency vector
    # transform to 0:1
    mu_g = pm.invlogit(mu_g0[sub_idx] + delta_mu_g0[sub_idx] * x)
    mu_h = pm.invlogit(mu_h0[sub_idx] + delta_mu_h0[sub_idx] * x)

    sigma_g = pm.invlogit(sigma_g0[sub_idx] + delta_sigma_g0[sub_idx] * x)
    sigma_h = pm.invlogit(sigma_h0[sub_idx] + delta_sigma_h0[sub_idx] * x)

    beta_g = pm.invlogit(beta_g0[sub_idx] + delta_beta_g0[sub_idx] * x)
    beta_h = pm.invlogit(beta_h0[sub_idx] + delta_beta_h0[sub_idx] * x)

    alpha = pm.invlogit(alpha0[sub_idx])

    # standardize time so can use invprobit function in pymc
    # no cumulative normal in pymc - only cumulative standard normal

    z_time_g = (time - mu_g) / sigma_g
    z_time_h = (time - mu_h) / sigma_h

    phi_g = pm.math.invprobit(z_time_g)  # Pr(g prep|time)
    phi_h = pm.math.invprobit(z_time_h)  # Pr(h prep|time)
    not_phi_g = 1 - phi_g  # Pr(g not prep|time)
    not_phi_h = 1 - phi_h  # Pr(h not prep|time)

    psi1 = not_phi_g * not_phi_h * alpha  # Pr(correct|h and g not prep)
    psi2 = pm.math.switch(
        congr > 0,  # Pr(correct|h prep, g not prep)
        not_phi_g * phi_h * beta_h,
        not_phi_g * phi_h * (1 - beta_h),
    )
    psi3 = phi_g * not_phi_h * beta_g  # Pr(correct|h not prep, g prep)
    psi4 = phi_g * phi_h * beta_g  # Pr(correct| h and g prep)

    theta = psi1 + psi2 + psi3 + psi4

    return theta


def get_theta3(mu_g0, mu_h0, sigma_g0, sigma_h0, beta_g0, beta_h0, alpha0, time, congr, sub_idx):
    # estimate theta - need time and congruency vector (easiest if you have congruency coded numerically where incongruent < 0 < congruent)
    # transform to 0:1
    # need to input sub idx for hierarchical model
    mu_g = pm.invlogit(mu_g0[sub_idx])
    mu_h = pm.invlogit(mu_h0[sub_idx])

    sigma_g = pm.invlogit(sigma_g0[sub_idx])
    sigma_h = pm.invlogit(sigma_h0[sub_idx])

    beta_g = pm.invlogit(beta_g0[sub_idx])
    beta_h = pm.invlogit(beta_h0[sub_idx])

    alpha = pm.invlogit(alpha0[sub_idx])

    # standardize time so can use invprobit function in pymc
    # no cumulative normal in pymc - only cumulative standard normal
    z_time_g = (time - mu_g) / sigma_g
    z_time_h = (time - mu_h) / sigma_h

    # get response preparation probs
    phi_g = pm.math.invprobit(z_time_g)  # Pr(g prep|time)
    phi_h = pm.math.invprobit(z_time_h)  # Pr(h prep|time)
    not_phi_g = 1 - phi_g  # Pr(g not prep|time)
    not_phi_h = 1 - phi_h  # Pr(h not prep|time)

    # multiply by weights
    psi1 = not_phi_g * not_phi_h * alpha  # Pr(correct|h and g not prep)
    psi2 = pm.math.switch(
        congr > 0,  # Pr(correct|h prep, g not prep)
        not_phi_g * phi_h * beta_h,
        not_phi_g * phi_h * (1 - beta_h),
    )
    psi3 = phi_g * not_phi_h * beta_g  # Pr(correct|h not prep, g prep)
    psi4 = phi_g * phi_h * beta_g  # Pr(correct| h and g prep)

    # sum products
    theta = psi1 + psi2 + psi3 + psi4

    return theta


def get_theta4(mu_g0, mu_h0, sigma_g0, sigma_h0, beta_g0, beta_h0, time, congr):
    # estimate theta - need time and congruency vector (easiest if you have congruency coded numerically where incongruent < 0 < congruent)
    # transform to 0:1
    # need to input sub idx for hierarchical model
    mu_g = pm.invlogit(mu_g0)
    mu_h = pm.invlogit(mu_h0)

    sigma_g = pm.invlogit(sigma_g0)
    sigma_h = pm.invlogit(sigma_h0)

    beta_g = pm.invlogit(beta_g0)
    beta_h = pm.invlogit(beta_h0)

    alpha = 0.5

    # standardize time so can use invprobit function in pymc
    # no cumulative normal in pymc - only cumulative standard normal
    z_time_g = (time - mu_g) / sigma_g
    z_time_h = (time - mu_h) / sigma_h

    # get response preparation probs
    phi_g = pm.math.invprobit(z_time_g)  # Pr(g prep|time)
    phi_h = pm.math.invprobit(z_time_h)  # Pr(h prep|time)
    not_phi_g = 1 - phi_g  # Pr(g not prep|time)
    not_phi_h = 1 - phi_h  # Pr(h not prep|time)

    # multiply by weights
    psi1 = not_phi_g * not_phi_h * alpha  # Pr(correct|h and g not prep)
    psi2 = pm.math.switch(
        congr > 0,  # Pr(correct|h prep, g not prep)
        not_phi_g * phi_h * beta_h,
        not_phi_g * phi_h * (1 - beta_h),
    )
    psi3 = phi_g * not_phi_h * beta_g  # Pr(correct|h not prep, g prep)
    psi4 = phi_g * phi_h * beta_g  # Pr(correct| h and g prep)

    # sum products
    theta = psi1 + psi2 + psi3 + psi4

    return theta


def fit_rpm(
    dat_fit,
    hier=True,
    cov=True,
    x_name="",
    sub_col="participant",
    pt_col="time",
    draws=3000,
    tune=3000,
    chains=4,
    cores=4,
    target_accept=0.95,
):
    if hier:
        sub_idxs, subjects = pd.factorize(dat_fit[sub_col])
        coords = {"subject": subjects, "obs_id": np.arange(len(sub_idxs))}

        # define model using with statement
        # input coords for subject and observation levels here
        if cov:
            with pm.Model(coords=coords) as rpm2_hc:
                # priors - from rpm stan code
                # get sub idxs
                sub_idx = pm.Data("sub_idx", sub_idxs, dims="obs_id")

                # group level means of interecepts and slopes
                mu_g_loc = pm.Normal("mu_g_loc", -1.0, 0.5)
                mu_h_loc = pm.Normal("mu_h_loc", -1.0, 0.5)
                sigma_g_loc = pm.Normal("sigma_g_loc", -2.0, 0.5)
                sigma_h_loc = pm.Normal("sigma_h_loc", -2.0, 0.5)
                beta_g_loc = pm.Normal("beta_g_loc", 2.0, 0.5)
                beta_h_loc = pm.Normal("beta_h_loc", 2.0, 0.5)
                alpha_loc = pm.Normal("alpha_loc", 0.0, 0.5)

                delta_mu_g_loc = pm.Normal("delta_mu_g_loc", 0.0, 0.5)
                delta_mu_h_loc = pm.Normal("delta_mu_h_loc", 0.0, 0.5)
                delta_sigma_g_loc = pm.Normal("delta_sigma_g_loc", 0.0, 0.5)
                delta_sigma_h_loc = pm.Normal("delta_sigma_h_loc", 0.0, 0.5)
                delta_beta_g_loc = pm.Normal("delta_beta_g_loc", 0.0, 0.5)
                delta_beta_h_loc = pm.Normal("delta_beta_h_loc", 0.0, 0.5)

                # group level sds of intercepts and slopes
                mu_g_scale = pm.HalfNormal("mu_g_scale", 0.5)
                mu_h_scale = pm.HalfNormal("mu_h_scale", 0.5)
                sigma_g_scale = pm.HalfNormal("sigma_g_scale", 0.5)
                sigma_h_scale = pm.HalfNormal("sigma_h_scale", 0.5)
                beta_g_scale = pm.HalfNormal("beta_g_scale", 0.5)
                beta_h_scale = pm.HalfNormal("beta_h_scale", 0.5)
                alpha_scale = pm.HalfNormal("alpha_scale", 0.5)

                delta_mu_g_scale = pm.HalfNormal("delta_mu_g_scale", 0.5)
                delta_mu_h_scale = pm.HalfNormal("delta_mu_h_scale", 0.5)
                delta_sigma_g_scale = pm.HalfNormal("delta_sigma_g_scale", 0.5)
                delta_sigma_h_scale = pm.HalfNormal("delta_sigma_h_scale", 0.5)
                delta_beta_g_scale = pm.HalfNormal("delta_beta_g_scale", 0.5)
                delta_beta_h_scale = pm.HalfNormal("delta_beta_h_scale", 0.5)

                # raw subject level priors on intercepts and slopes
                mu_g_raw = pm.Normal("mu_g_raw", 0.0, 1.0, dims="subject")
                mu_h_raw = pm.Normal("mu_h_raw", 0.0, 1.0, dims="subject")
                sigma_g_raw = pm.Normal("sigma_g_raw", 0.0, 1.0, dims="subject")
                sigma_h_raw = pm.Normal("sigma_h_raw", 0.0, 1.0, dims="subject")
                beta_g_raw = pm.Normal("beta_g_raw", 0.0, 1.0, dims="subject")
                beta_h_raw = pm.Normal("beta_h_raw", 0.0, 1.0, dims="subject")
                alpha_raw = pm.Normal("beta_raw", 0.0, 1.0, dims="subject")

                delta_mu_g_raw = pm.Normal("delta_mu_g_raw", 0.0, 1.0, dims="subject")
                delta_mu_h_raw = pm.Normal("delta_mu_h_raw", 0.0, 1.0, dims="subject")
                delta_sigma_g_raw = pm.Normal("delta_sigma_g_raw", 0.0, 1.0, dims="subject")
                delta_sigma_h_raw = pm.Normal("delta_sigma_h_raw", 0.0, 1.0, dims="subject")
                delta_beta_g_raw = pm.Normal("delta_beta_g_raw", 0.0, 1.0, dims="subject")
                delta_beta_h_raw = pm.Normal("delta_beta_h_raw", 0.0, 1.0, dims="subject")

                # subject level priors on intercepts and slopes
                mu_g0 = pm.Deterministic("mu_g0", mu_g_raw * mu_g_scale + mu_g_loc)
                mu_h0 = pm.Deterministic("mu_h0", mu_h_raw * mu_h_scale + mu_h_loc)
                sigma_g0 = pm.Deterministic("sigma_g0", sigma_g_raw * sigma_g_scale + sigma_g_loc)
                sigma_h0 = pm.Deterministic("sigma_h0", sigma_h_raw * sigma_h_scale + sigma_h_loc)
                beta_g0 = pm.Deterministic("beta_g0", beta_g_raw * beta_g_scale + beta_g_loc)
                beta_h0 = pm.Deterministic("beta_h0", beta_h_raw * beta_h_scale + beta_h_loc)
                alpha0 = pm.Deterministic("alpha0", alpha_raw * alpha_scale + alpha_loc)

                delta_mu_g0 = pm.Deterministic("delta_mu_g0", delta_mu_g_raw * delta_mu_g_scale + delta_mu_g_loc)
                delta_mu_h0 = pm.Deterministic("delta_mu_h0", delta_mu_h_raw * delta_mu_h_scale + delta_mu_h_loc)
                delta_sigma_g0 = pm.Deterministic(
                    "delta_sigma_g0", delta_sigma_g_raw * delta_sigma_g_scale + delta_sigma_g_loc
                )
                delta_sigma_h0 = pm.Deterministic(
                    "delta_sigma_h0", delta_sigma_h_raw * delta_sigma_h_scale + delta_sigma_h_loc
                )
                delta_beta_g0 = pm.Deterministic(
                    "delta_beta_g0", delta_beta_g_raw * delta_beta_g_scale + delta_beta_g_loc
                )
                delta_beta_h0 = pm.Deterministic(
                    "delta_beta_h0", delta_beta_h_raw * delta_beta_h_scale + delta_beta_h_loc
                )

                # transformations
                theta = get_theta2(
                    mu_g0=mu_g0,
                    mu_h0=mu_h0,
                    sigma_g0=sigma_g0,
                    sigma_h0=sigma_h0,
                    beta_g0=beta_g0,
                    beta_h0=beta_h0,
                    alpha0=alpha0,
                    delta_mu_g0=delta_mu_g0,
                    delta_mu_h0=delta_mu_h0,
                    delta_sigma_g0=delta_sigma_g0,
                    delta_sigma_h0=delta_sigma_h0,
                    delta_beta_g0=delta_beta_g0,
                    delta_beta_h0=delta_beta_h0,
                    time=dat_fit[pt_col].values,
                    congr=dat_fit["congr"].values,
                    x=dat_fit[x_name].values,
                    sub_idx=sub_idx,
                )

                # likelihood
                y_obs = pm.Bernoulli("y_obs", theta, observed=dat_fit["accuracy"].values, dims="obs_id")

                fit = pm.sample(draws=draws, tune=tune, cores=cores, chains=chains, target_accept=target_accept)

            return fit
        else:
            with pm.Model(coords=coords) as rpm2_h:
                # priors - from rpm stan code
                # get sub idxs
                sub_idx = pm.Data("sub_idx", sub_idxs, dims="obs_id")

                # group level means of interecepts and slopes
                mu_g_loc = pm.Normal("mu_g_loc", -1.0, 0.5)
                mu_h_loc = pm.Normal("mu_h_loc", -1.0, 0.5)
                sigma_g_loc = pm.Normal("sigma_g_loc", -2.0, 0.5)
                sigma_h_loc = pm.Normal("sigma_h_loc", -2.0, 0.5)
                beta_g_loc = pm.Normal("beta_g_loc", 2.0, 0.5)
                beta_h_loc = pm.Normal("beta_h_loc", 2.0, 0.5)
                alpha_loc = pm.Normal("alpha_loc", 0.0, 0.5)

                # group level sds of intercepts and slopes
                mu_g_scale = pm.HalfNormal("mu_g_scale", 0.5)
                mu_h_scale = pm.HalfNormal("mu_h_scale", 0.5)
                sigma_g_scale = pm.HalfNormal("sigma_g_scale", 0.5)
                sigma_h_scale = pm.HalfNormal("sigma_h_scale", 0.5)
                beta_g_scale = pm.HalfNormal("beta_g_scale", 0.5)
                beta_h_scale = pm.HalfNormal("beta_h_scale", 0.5)
                alpha_scale = pm.HalfNormal("alpha_scale", 0.5)

                # raw subject level priors on intercepts and slopes
                # using non-centered parameterization
                mu_g_raw = pm.Normal("mu_g_raw", 0.0, 1.0, dims="subject")
                mu_h_raw = pm.Normal("mu_h_raw", 0.0, 1.0, dims="subject")
                sigma_g_raw = pm.Normal("sigma_g_raw", 0.0, 1.0, dims="subject")
                sigma_h_raw = pm.Normal("sigma_h_raw", 0.0, 1.0, dims="subject")
                beta_g_raw = pm.Normal("beta_g_raw", 0.0, 1.0, dims="subject")
                beta_h_raw = pm.Normal("beta_h_raw", 0.0, 1.0, dims="subject")
                alpha_raw = pm.Normal("beta_raw", 0.0, 1.0, dims="subject")

                # subject level priors on intercepts and slopes
                mu_g0 = pm.Deterministic("mu_g0", mu_g_raw * mu_g_scale + mu_g_loc, dims="subject")
                mu_h0 = pm.Deterministic("mu_h0", mu_h_raw * mu_h_scale + mu_h_loc, dims="subject")
                sigma_g0 = pm.Deterministic("sigma_g0", sigma_g_raw * sigma_g_scale + sigma_g_loc, dims="subject")
                sigma_h0 = pm.Deterministic("sigma_h0", sigma_h_raw * sigma_h_scale + sigma_h_loc, dims="subject")
                beta_g0 = pm.Deterministic("beta_g0", beta_g_raw * beta_g_scale + beta_g_loc, dims="subject")
                beta_h0 = pm.Deterministic("beta_h0", beta_h_raw * beta_h_scale + beta_h_loc, dims="subject")
                alpha0 = pm.Deterministic("alpha0", alpha_raw * alpha_scale + alpha_loc, dims="subject")

                # transformations
                theta = get_theta3(
                    mu_g0,
                    mu_h0,
                    sigma_g0,
                    sigma_h0,
                    beta_g0,
                    beta_h0,
                    alpha0,
                    time=dat_fit[pt_col].values,
                    congr=dat_fit["congr"].values,
                    sub_idx=sub_idx,
                )

                # likelihood
                y_obs = pm.Bernoulli("y_obs", theta, observed=dat_fit["accuracy"].values, dims="obs_id")

                fit = pm.sample(draws=draws, tune=tune, cores=cores, chains=chains, target_accept=target_accept)

            return fit

    else:
        # define model using with statement
        # input coords for subject and observation levels here
        with pm.Model() as rpm2_s:
            # priors - from rpm stan code
            # get sub idxs
            # sub_idx = pm.Data("sub_idx", sub_idxs, dims="obs_id")

            # group level means of interecepts and slopes
            mu_g_loc = pm.Normal("mu_g_loc", -1.0, 0.5)
            mu_h_loc = pm.Normal("mu_h_loc", -1.0, 0.5)
            sigma_g_loc = pm.Normal("sigma_g_loc", -2.0, 0.5)
            sigma_h_loc = pm.Normal("sigma_h_loc", -2.0, 0.5)
            beta_g_loc = pm.Normal("beta_g_loc", 2.0, 0.5)
            beta_h_loc = pm.Normal("beta_h_loc", 2.0, 0.5)

            # transformations
            theta = get_theta4(
                mu_g_loc,
                mu_h_loc,
                sigma_g_loc,
                sigma_h_loc,
                beta_g_loc,
                beta_h_loc,
                time=dat_fit[pt_col].values,
                congr=dat_fit["congr"].values,
            )

            # likelihood
            y_obs = pm.Bernoulli("y_obs", theta, observed=dat_fit["accuracy"].values)

            fit = pm.sample(draws=draws, tune=tune, cores=cores, chains=chains, target_accept=target_accept)

        return fit
