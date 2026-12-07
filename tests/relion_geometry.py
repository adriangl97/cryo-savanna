# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""RELION 5's projection of a tilt series, written out independently of hand_runner.py (numpy only: the fake
CTFFIND of test_hand.py imports it too)."""

import numpy as np

NX = 512


def _t(x, y, z):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


def _rot(axis, deg):
    """t3Matrix::rotation of RELION 5 (Rodrigues' formula, degrees) as a 4×4."""
    n = np.array(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    s = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    nnt = np.outer(n, n)
    m = np.eye(4)
    m[:3, :3] = nnt + np.cos(a) * (np.eye(3) - nnt) + np.sin(a) * s
    return m


def relion_depth(xtilt, ytilt, zrot, xs, ys, px, u, v, plane=(0.0, 0.0), size=(4000, 4000, 1500), image=(NX, NX)):
    """The depth (getDepthOffset) of the specimen point seen at image pixel (u, v), the specimen a plane through
    the tomogram's centre with normal (a, b, 1), from RELION's own projection matrix."""
    w0, h0, d0 = size
    proj = (_t(xs / px, ys / px, 0) @ _t(image[0] // 2, image[1] // 2, 0) @ _rot([0, 0, 1], zrot)
            @ _rot([0, 1, 0], ytilt) @ _rot([1, 0, 0], xtilt) @ _t(-(w0 // 2), -(h0 // 2), -(d0 // 2)))
    centre = np.array([w0 / 2.0, h0 / 2.0, d0 / 2.0])
    a, b = plane
    m = np.array([proj[0, :3], proj[1, :3], [a, b, 1.0]])
    rhs = np.array([u - proj[0, 3], v - proj[1, 3], np.dot([a, b, 1.0], centre)])
    p = np.linalg.solve(m, rhs)
    return (proj @ np.append(p, 1.0))[2] - (proj @ np.append(centre, 1.0))[2]
