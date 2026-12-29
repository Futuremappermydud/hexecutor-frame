#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Derive the polynomial coefficients in hx_mathf.c and check that the file has them.

Each fit minimises the largest error relative to the function's result, by Lawson's iteratively reweighted
least squares. The coefficients are rounded to single precision one at a time, lowest power first, and the
rest are refitted after each. Needs NumPy. Exits with 1 when hx_mathf.c differs.
"""

import math
import pathlib
import re
import sys

import numpy as np


def minimax(powers, target, weight, x):
    a = np.stack([x**p for p in powers], 1) * weight[:, None]
    t = target * weight
    w = np.ones(len(x)) / len(x)
    best = (np.inf, None)
    for _ in range(3000):
        s = np.sqrt(w)
        c = np.linalg.lstsq(a * s[:, None], t * s, rcond=None)[0]
        e = np.abs(a @ c - t)
        if e.max() < best[0]:
            best = (e.max(), c)
        w = w * (e + 1e-30)
        w /= w.sum()
    return best


def fit(powers, target, weight, x):
    """Single-precision coefficients, with the largest error before and after rounding them."""
    out, rest, exact = [], target.copy(), None
    for i, power in enumerate(powers):
        error, c = minimax(powers[i:], rest, weight, x)
        exact = error if exact is None else exact
        out.append(float(np.float32(c[0])))
        rest = rest - out[-1] * x**power
    return out, exact, np.abs(rest * weight).max()


def nodes(a, b, n=1500):
    return (a + b) / 2 + (b - a) / 2 * np.cos(np.pi * (np.arange(n) + 0.5) / n)


def series(x, coefficients):
    s = np.zeros_like(x)
    for c in reversed(coefficients):
        s = s * x + c
    return s


def fits():
    """(name, coefficients, error, error after rounding), lowest power first."""
    # e^r = 1 + r + r^2 P(r)
    r = nodes(-math.log(2) / 2 * 1.0001, math.log(2) / 2 * 1.0001)
    p = series(r, [1 / math.factorial(k) for k in range(2, 22)])
    yield ("exp", *fit(range(5), p, r**2 / np.exp(r), r))
    # log(1 + f) = f - f^2 / 2 + f^3 Q(f)
    f = nodes(math.sqrt(0.5) - 1 - 1e-4, math.sqrt(2) - 1 + 1e-4)
    q = series(f, [(1 if k % 2 else -1) / k for k in range(3, 121)])
    yield ("log", *fit(range(9), q, np.abs(f**3 / np.log1p(f)), f))
    # sin(r) = r + r^3 S(r^2) and cos(r) = 1 - r^2 / 2 + r^4 C(r^2)
    r = nodes(1e-3, math.pi / 4 * 1.01)
    s = series(r * r, [(-1) ** k / math.factorial(2 * k + 1) for k in range(1, 13)])
    yield ("sin", *fit([0, 2, 4], s, r**3 / np.sin(r), r))
    c = series(r * r, [(-1) ** k / math.factorial(2 * k) for k in range(2, 13)])
    yield ("cos", *fit([0, 2, 4], c, r**4 / np.cos(r), r))


# The statements of hx_mathf.c that hold each polynomial's coefficients, lowest power first.
PLACES = {
    "exp": r"const float a = .*0x1\.f.*\n.*return 1\.0f \+ .*",
    "log": r"const float a = .*-0x1.*\n.*const float c = .*\n.*const float q = .*",
    "sin": r"const float s = MADD\(r, .*",
    "cos": r"const float c = h \+ .*",
}


def main():
    source = (pathlib.Path(__file__).parent / "hx_mathf.c").read_text()
    same = True
    for name, fitted, error, rounded in fits():
        places = re.findall(PLACES[name], source)
        found = [float.fromhex(v) for v in re.findall(r"-?0x1\.[0-9a-f]+p[-+]?\d+(?=f)", "".join(places))]
        ok = found == fitted
        same &= ok
        print(f"{name}: error 2^{math.log2(error):.1f}, rounded 2^{math.log2(rounded):.1f}, "
              f"{'as in' if ok else 'DIFFERS from'} hx_mathf.c")
        for value in fitted:
            print(f"  {value.hex()}")
        if not ok:
            print("  hx_mathf.c:", *(v.hex() for v in found))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
