#!/usr/bin/env python

"""
Generate soil samples according to Rosetta3.

For model 1, mean and standard deviations of the log ksat, alpha and shape_vg are taken
from https://www.ars.usda.gov/pacific-west-area/riverside-ca/agricultural-water-efficiency-and-salinity-research-unit/docs/model/rosetta-class-average-hydraulic-parameters/
updated with the ratios of Table 1 of Zhang & Schaap (2017, http://dx.doi.org/10.1016/j.jhydrol.2017.01.004).
The distributions are assumed gaussian as argued in the same reference.

For model 3 the rosetta-soil package is used.
"""

# Standard imports

from typing import Callable

# Third party imports
import numpy as np
import pandas as pd
from rosetta import Rosetta


# -----------------------------------------------------------------------------------------------
# Constants: Rosetta3 (H1w) class-average gaussian parameters
# -----------------------------------------------------------------------------------------------
#
# Mean and standard deviation of the (multi-)Gaussian distributions of hydraulic
# conductivity (ksat), scale parameter (alpha) and shape parameter (n) of the vGM
# parametrization, and of the residual (thetares) and saturated (thetasat) water
# contents, per textural class.
#
# Values are the H1w class averages of Rosetta3 (Zhang & Schaap, 2017, Table 1),
# applied to the H1 values of Rosetta1 (Schaap et al., 2001):
#   - thetares/thetasat: mean and sd multiplied by the Table 1 ratios
#   - alpha/n: mean shifted by log10(ratio) (they are log10-transformed values);
#     sd multiplied by the Table 1 sd-ratio
#   - ksat: unchanged (ratio = 1.00 for all classes)
#
# Units:
#   - ksat  : log10(cm/day)
#   - alpha : log10(1/cm)
#   - n     : log10(-)
#   - thetares, thetasat : cm3/cm3
#
# Remark: parameters are drawn independently; the (moderate) correlations reported
# in Zhang & Schaap (2017) are not accounted for.

DEFAULT_BOUNDS = {
    'ksat': [0, np.inf],        # m/s
    'alpha': [0, np.inf],       # m
    'n': [1, np.inf],           # -
    'thetares': [0, 1],         # m3/m3
    'thetasat': [0, 1]          # m3/m3
}

SOIL_PARAMETERS = {

    'CLAY': {
        'ksat': [1.169, 0.92],
        'alpha': [-2.069, 0.632],
        'n': [0.098, 0.070],
        'thetares': [0.130, 0.106],
        'thetasat': [0.459, 0.085]
    },

    'CLAY_LOAM': {
        'ksat': [0.913, 1.09],
        'alpha': [-2.030, 0.649],
        'n': [0.147, 0.102],
        'thetares': [0.104, 0.073],
        'thetasat': [0.433, 0.084]
    },

    'LOAM': {
        'ksat': [1.081, 0.92],
        'alpha': [-2.183, 0.642],
        'n': [0.150, 0.112],
        'thetares': [0.088, 0.074],
        'thetasat': [0.399, 0.094]
    },

    'LOAM_SAND': {
        'ksat': [2.022, 0.64],
        'alpha': [-1.608, 0.456],
        'n': [0.229, 0.144],
        'thetares': [0.059, 0.040],
        'thetasat': [0.382, 0.064]
    },

    'SAND': {
        'ksat': [2.808, 0.59],
        'alpha': [-1.485, 0.243],
        'n': [0.461, 0.171],
        'thetares': [0.055, 0.028],
        'thetasat': [0.364, 0.048]
    },

    'SAND_CLAY': {
        'ksat': [1.055, 0.89],
        'alpha': [-1.601, 0.513],
        'n': [0.091, 0.062],
        'thetares': [0.147, 0.096],
        'thetasat': [0.381, 0.047]
    },

    'SAND_CLAY_LOAM': {
        'ksat': [1.12, 0.85],
        'alpha': [-1.913, 0.625],
        'n': [0.120, 0.109],
        'thetares': [0.096, 0.080],
        'thetasat': [0.380, 0.055]
    },

    'SAND_LOAM': {
        'ksat': [1.583, 0.66],
        'alpha': [-1.782, 0.566],
        'n': [0.161, 0.108],
        'thetares': [0.060, 0.060],
        'thetasat': [0.379, 0.075]
    },

    'SILT': {
        'ksat': [1.641, 0.27],
        'alpha': [-2.218, 0.282],
        'n': [0.200, 0.108],
        'thetares': [0.065, 0.033],
        'thetasat': [0.474, 0.083]
    },

    'SILT_CLAY': {
        'ksat': [0.983, 0.57],
        'alpha': [-1.998, 0.640],
        'n': [0.103, 0.085],
        'thetares': [0.124, 0.117],
        'thetasat': [0.471, 0.090]
    },

    'SILT_CLAY_LOAM': {
        'ksat': [1.046, 0.76],
        'alpha': [-2.270, 0.507],
        'n': [0.157, 0.107],
        'thetares': [0.115, 0.075],
        'thetasat': [0.472, 0.095]
    },

    'SILT_LOAM': {
        'ksat': [1.261, 0.74],
        'alpha': [-2.463, 0.473],
        'n': [0.189, 0.125],
        'thetares': [0.085, 0.070],
        'thetasat': [0.426, 0.083]
    }
}


# -----------------------------------------------------------------------------------------------
# Methods to sample soil hydraulic properties
# -----------------------------------------------------------------------------------------------


def sample_from_class(name, N, bounds=None):
    """
    Return a dataframe with N values of hydraulic conductivity [m/s], scale [m]
    and shape [-] parameters (from the vGM parametrization), generated according
    to the given textural class (Rosetta3 M1).

    All parameters are drawn independently from gaussian distributions whose
    means and standard deviations are given by SOIL_PARAMETERS[name]. Candidates
    falling outside the bounds, or violating thetares < thetasat, are rejected
    and redrawn until N valid samples are obtained.
    """

    if bounds is None:
        bounds = DEFAULT_BOUNDS

    p = SOIL_PARAMETERS[name]

    n_drawn = 2 * N
    while True:

        # Draw candidates in log space (ksat, alpha, n) and linear space (theta)
        log_ksat = np.random.normal(loc=p['ksat'][0], scale=p['ksat'][1], size=n_drawn)
        log_alpha = np.random.normal(loc=p['alpha'][0], scale=p['alpha'][1], size=n_drawn)
        log_n = np.random.normal(loc=p['n'][0], scale=p['n'][1], size=n_drawn)
        thetares = np.random.normal(loc=p['thetares'][0], scale=p['thetares'][1], size=n_drawn)
        thetasat = np.random.normal(loc=p['thetasat'][0], scale=p['thetasat'][1], size=n_drawn)

        # Unit conversions: ksat log10(cm/day) -> m/s, alpha log10(1/cm) -> m
        ksat = 1e-2 / (24 * 60 * 60) * 10**log_ksat
        scale_vg = 1e-2 / 10**log_alpha
        shape_vg = 10**log_n

        # Acceptance: all bounds respected and thetares < thetasat
        valid = (
            (ksat > bounds['ksat'][0]) & (ksat < bounds['ksat'][1])
            & (scale_vg > bounds['alpha'][0]) & (scale_vg < bounds['alpha'][1])
            & (shape_vg > bounds['n'][0]) & (shape_vg < bounds['n'][1])
            & (thetares >= bounds['thetares'][0]) & (thetares <= bounds['thetares'][1])
            & (thetasat >= bounds['thetasat'][0]) & (thetasat <= bounds['thetasat'][1])
            & (thetares < thetasat)
        )

        if valid.sum() < N:
            n_drawn *= 2
        else:
            idx = np.where(valid)[0][:N]
            break

    ksat = ksat[idx]
    scale_vg = scale_vg[idx]
    shape_vg = shape_vg[idx]
    thetares = thetares[idx]
    thetasat = thetasat[idx]

    drive_vg = vg_capillary_drive(shape_vg, scale_vg)
    shape_bc, scale_bc = vG_to_BC(shape_vg, scale_vg)
    drive_bc = bc_capillary_drive(shape_bc, scale_bc)

    df = pd.DataFrame(
        np.array([ksat, scale_vg, shape_vg, scale_bc, shape_bc, thetares, thetasat, drive_vg, drive_bc]).T,
        index=range(N),
        columns=['ksat', 'scale_vg', 'shape_vg', 'scale_bc', 'shape_bc', 'thetares', 'thetasat', 'drive_vg', 'drive_bc']
    )

    return df


def sample_from_fraction(sand, silt: Callable, N: int, n=20):
    """
    Return a dataframe with N values of hydraulic conductivity [m/s], scale [m]
    and shape [-] parameters (from the vGM parametrization), generated according
    to the sand and silt fraction. Parameters are generated with Rosetta3 M2.

    Use int or float (btw. 0 and 100) for a single sand fraction.
    Use a tuple to indicate min and max sand fractions to consider a range of
    fractions.
    Silt is given as a function of sand fraction.

    Parameters:
    -----------
    sand: int or tuple
        Sand fraction, or min and max sand fractions.
    silt: function
        Function returning silt fraction from sand fraction.
    N: int
        Sample size
    n: int
        Number of sample drawn per sand fraction. Must divide N.
    """

    assert N % n == 0

    rose32 = Rosetta(rosetta_version=3, model_code=2)

    if type(sand) == float or type(sand) == int:
        n = N
        sand = np.array([sand])
    else:
        sand = np.random.uniform(low=sand[0], high=sand[1], size=int(N/n))

    silt = silt(sand)
    clay = 100 - silt - sand
    data = [[*v] for v in zip(sand, silt, clay)]
    retc, ksat = rose32.predict(data)

    idx = np.random.choice(1000, size=n)
    ksat = 1e-2 / (24 * 3600) * 10**ksat[idx, :, 0].flatten()
    scale_vg = 1e-2 / 10**retc[idx, :, 2].flatten()
    shape_vg = 10**retc[idx, :, 3].flatten()
    thetares = retc[idx, :, 0].flatten()
    thetasat = retc[idx, :, 1].flatten()
    drive_vg = vg_capillary_drive(shape_vg, scale_vg)
    shape_bc, scale_bc = vG_to_BC(shape_vg, scale_vg)
    drive_bc = bc_capillary_drive(shape_bc, scale_bc)

    df = pd.DataFrame(
        np.array([ksat, scale_vg, shape_vg, scale_bc, shape_bc, thetares, thetasat, drive_vg, drive_bc]).T,
        index=range(N),
        columns=['ksat', 'scale_vg', 'shape_vg', 'scale_bc', 'shape_bc', 'thetares', 'thetasat', 'drive_vg', 'drive_bc']
    )

    return df


# -----------------------------------------------------------------------------------------------
# Methods to compute derived quantities
# -----------------------------------------------------------------------------------------------


def vG_to_BC(shape_vg, scale_vg):

    """
    Convert van Genuchten parameters to Brooks-Corey parameters according to the equivalence relation
    proposed in 10.1029/96WR00069. It is based on conservation of the capillary drive.


    van Genuchten-Mualem:
    S = [1 + (psi / scale)**n]**-m, with m = 1 - 1 / n
    Kr = S**0.5 [1 - (1 - S**1/m)**m]**2

    Brooks-Corey-Burdine:
    S = (psi / scale)**lambda
    Kr = (psi / scale)**-(2 + 3 lambda)
    or, Kr = S**p, with p = 3 + 2 / lambda

    Equivalence:
    - conservation of the asymptote of psi(S) -> p = (3n - 1)/(n-1) or equiv. lam = n - 1
    - conservation of capillary drive implies the implemented relation.
    """

    shape_bc = shape_vg - 1

    p = (3 * shape_vg - 1) / (shape_vg - 1)
    A = (p + 3) / (2 * p * (p - 1))
    B = (147.8 + 8.1 * p + 0.092 * p**2) / (55.6 + 7.4 * p + p**2)
    scale_bc = scale_vg * A * B

    return shape_bc, scale_bc

def bc_capillary_drive(shape_bc, scale_bc):
    """
    Compute Brooks-Corey capillary drive.
    """

    psi_f = scale_bc * (2 + 3 * shape_bc) / (1 + 3 * shape_bc)

    return psi_f

def vg_capillary_drive(shape_vg, scale_vg):
    """
    Compute approximate van Genucthen capillary drive.
    The approximate expression is validated in 10.1029/96WR00069.
    """

    m = 1 - 1 / shape_vg
    psi_f = scale_vg * (0.046 * m + 2.07 * m**2 + 19.5 * m**3) / (1 + 4.7 * m + 16 * m**2)

    return psi_f