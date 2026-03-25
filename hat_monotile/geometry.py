"""Geometry primitives for the hat monotile tiling.

All affine transforms are stored as 2x3 NumPy float64 arrays representing:
    | a  b  tx |
    | c  d  ty |
    | 0  0   1 |  (implicit)
"""

import numpy as np
from numpy.typing import NDArray

# √3/2 — fundamental hex grid constant
HR3: float = np.sqrt(3) / 2

# 2x3 identity affine transform
IDENTITY: NDArray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def hex_pt(x: float, y: float) -> NDArray:
    """Convert hex grid coordinates to Cartesian (x + 0.5*y, HR3*y)."""
    return np.array([x + 0.5 * y, HR3 * y], dtype=np.float64)


def transform_pt(M: NDArray, p: NDArray) -> NDArray:
    """Apply a 2x3 affine transform M to a 2D point p."""
    return M[:, :2] @ p + M[:, 2]


def mul_transforms(A: NDArray, B: NDArray) -> NDArray:
    """Compose two 2x3 affine transforms: return A * B."""
    # Expand to 3x3, multiply, then slice back to 2x3
    A3 = np.vstack([A, [0.0, 0.0, 1.0]])
    B3 = np.vstack([B, [0.0, 0.0, 1.0]])
    return (A3 @ B3)[:2, :]


def inv_transform(T: NDArray) -> NDArray:
    """Return the inverse of a 2x3 affine transform."""
    T3 = np.vstack([T, [0.0, 0.0, 1.0]])
    inv = np.linalg.inv(T3)
    return inv[:2, :]


def make_rotation(angle: float) -> NDArray:
    """Return a 2x3 rotation transform for the given angle (radians)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0]], dtype=np.float64)


def make_translation(tx: float, ty: float) -> NDArray:
    """Return a 2x3 translation transform."""
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float64)


def match_seg(p: NDArray, q: NDArray) -> NDArray:
    """Return similarity transform mapping (0,0)→p and (1,0)→q."""
    return np.array(
        [
            [q[0] - p[0], p[1] - q[1], p[0]],
            [q[1] - p[1], q[0] - p[0], p[1]],
        ],
        dtype=np.float64,
    )


def match_two(p1: NDArray, q1: NDArray, p2: NDArray, q2: NDArray) -> NDArray:
    """Return transform T such that T(p1)=p2 and T(q1)=q2."""
    return mul_transforms(match_seg(p2, q2), inv_transform(match_seg(p1, q1)))


def rot_about(p: NDArray, angle: float) -> NDArray:
    """Return a rotation transform of `angle` radians around point p."""
    return mul_transforms(
        make_translation(p[0], p[1]),
        mul_transforms(make_rotation(angle), make_translation(-p[0], -p[1])),
    )


def intersect(p1: NDArray, q1: NDArray, p2: NDArray, q2: NDArray) -> NDArray:
    """Return the intersection point of lines (p1,q1) and (p2,q2)."""
    d1 = q1 - p1
    d2 = q2 - p2
    # Solve p1 + t*d1 = p2 + s*d2  →  [d1 | -d2] [t; s] = p2 - p1
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    b = p2 - p1
    t, _ = np.linalg.solve(A, b)
    return p1 + t * d1


# Hat tile outline — 13 vertices in hex-grid coordinates
HAT_OUTLINE: NDArray = np.array(
    [
        hex_pt(0, 0),
        hex_pt(-1, -1),
        hex_pt(0, -2),
        hex_pt(2, -2),
        hex_pt(2, -1),
        hex_pt(4, -2),
        hex_pt(5, -1),
        hex_pt(4, 0),
        hex_pt(3, 0),
        hex_pt(2, 2),
        hex_pt(0, 3),
        hex_pt(0, 2),
        hex_pt(-1, 2),
    ],
    dtype=np.float64,
)
