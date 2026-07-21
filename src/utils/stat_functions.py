"""
File: src/utils/stat_functions.py

I implement the standard normal cumulative distribution function N(.)
and its inverse G(.) = N^{-1}(.) myself in this module, using only the
Python standard library `math` module, instead of importing them from
scipy. I made this choice for two reasons: first, it removes a heavy
external dependency from the single most important calculation in this
whole project (the Basel capital formula); second, and more important to
me, it forces the inverse-CDF logic to be visible and auditable in this
codebase rather than hidden inside a compiled C extension.

N(x) has an exact closed form in terms of the error function, so I use
math.erf directly (this is not an approximation). Its inverse has no
closed form, so I use Peter Acklam's well-known rational approximation,
which is accurate to about 1.15e-9 across the full (0,1) domain, and then
sharpen it with one step of Halley's method, which pushes the error down
to machine precision. I derive both of these in full in
docs/math_and_logic.tex.
"""

import math


def norm_cdf(x):
    """
    Standard normal CDF: N(x) = 0.5 * (1 + erf(x / sqrt(2)))
    This is exact (erf is implemented to full double precision in the
    Python standard library), not an approximation.
    """
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x):
    """
    Standard normal probability density function:
        phi(x) = (1 / sqrt(2*pi)) * e^(-x^2 / 2)
    I need this for the Halley's-method refinement step inside norm_ppf.
    """
    return (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)


# Coefficients for Peter Acklam's rational approximation to the inverse
# standard normal CDF. These are the published constants for his
# algorithm (see docs/math_and_logic.tex for the full reference and
# derivation notes).
_ACKLAM_A = [
    -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
    1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
]
_ACKLAM_B = [
    -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
    6.680131188771972e+01, -1.328068155288572e+01,
]
_ACKLAM_C = [
    -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
    -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
]
_ACKLAM_D = [
    7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
    3.754408661907416e+00,
]

_P_LOW = 0.02425
_P_HIGH = 1 - _P_LOW


def norm_ppf(p):
    """
    Inverse standard normal CDF G(p), i.e. the value x such that
    N(x) = p. I split the domain into three regions exactly the way
    Acklam's algorithm does: a lower tail, a central region, and an
    upper tail, each with its own rational polynomial approximation.
    """
    if p <= 0.0:
        raise ValueError("norm_ppf is only defined for p in (0, 1); got p <= 0.")
    if p >= 1.0:
        raise ValueError("norm_ppf is only defined for p in (0, 1); got p >= 1.")

    if p < _P_LOW:
        # Lower tail.
        q = math.sqrt(-2 * math.log(p))
        numerator = (((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q + _ACKLAM_C[5])
        denominator = ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1)
        x = numerator / denominator

    elif p <= _P_HIGH:
        # Central region.
        q = p - 0.5
        r = q * q
        numerator = (((((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r + _ACKLAM_A[3]) * r + _ACKLAM_A[4]) * r + _ACKLAM_A[5]) * q
        denominator = (((((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r + _ACKLAM_B[2]) * r + _ACKLAM_B[3]) * r + _ACKLAM_B[4]) * r + 1)
        x = numerator / denominator

    else:
        # Upper tail (mirror of the lower tail).
        q = math.sqrt(-2 * math.log(1 - p))
        numerator = (((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q + _ACKLAM_C[5])
        denominator = ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1)
        x = -numerator / denominator

    # One step of Halley's rational method refines the Acklam
    # approximation (relative error ~1.15e-9) down to essentially
    # machine precision:
    #   x_new = x - e / (phi(x) * (1 + x*e / (2*phi(x))))
    # where e = N(x) - p.
    e = 0.5 * math.erfc(-x / math.sqrt(2.0)) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    x = x - u / (1.0 + x * u / 2.0)

    return x
