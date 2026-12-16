"""Closed-form steady-state MSD of the 3D chiral ABP under stochastic resetting (manuscript Sec. 3):
complete resetting (r,u) -> (0,u0) and partial resetting (r,u) -> (a r,u0)."""
import numpy as np


def msd_ss(Dr, r, omega, D, v0, uz):
    """<r^2>^st under complete resetting."""
    Dr = np.asarray(Dr, dtype=float)
    lam = r + 2*Dr
    return 6*D/r + 2*v0**2/(r*(omega**2+lam**2))*(lam+omega**2*(2*Dr+r*uz**2)/(lam*(r+6*Dr)))


def mean_sq_r0(Dr, r, omega, v0, uz):
    """|<r>^st|^2 under complete resetting."""
    lam = r + 2*np.asarray(Dr, dtype=float)
    return v0**2*(uz**2/lam**2+(1-uz**2)/(lam**2+omega**2))


def msd_partial(Dr, r, omega, D, v0, uz, a):
    """<r^2>^st under partial resetting with factor a (a=0: complete resetting)."""
    a = np.asarray(a, dtype=float)
    return msd_ss(Dr, r, omega, D, v0, uz)/(1-a**2)+2*a/(1+a)*mean_sq_r0(Dr, r, omega, v0, uz)/(1-a)**2
