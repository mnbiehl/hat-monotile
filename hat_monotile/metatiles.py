"""MetaTile class and H/T/P/F init definitions for the hat monotile tiling.

MetaTiles define the hierarchical substitution structure: each MetaTile has
an outline shape and a list of children (sub-tiles with their transforms).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from hat_monotile.geometry import (
    HR3,
    HAT_OUTLINE,
    transform_pt,
    mul_transforms,
    make_translation,
    match_two,
)


@dataclass
class Child:
    """A child within a MetaTile: transform + reference to geometry."""
    transform: NDArray[np.float64]
    geom: MetaTile


@dataclass
class MetaTile:
    """A hierarchical metatile with an outline shape and children."""
    shape: NDArray[np.float64]  # (N, 2) polygon outline
    width: int                   # scale level
    children: list[Child] = field(default_factory=list)

    def add_child(self, transform: NDArray, geom: MetaTile) -> None:
        self.children.append(Child(transform=transform, geom=geom))

    def eval_child(self, child_idx: int, vertex_idx: int) -> NDArray[np.float64]:
        """Evaluate a child's vertex in parent coordinates."""
        ch = self.children[child_idx]
        return transform_pt(ch.transform, ch.geom.shape[vertex_idx])

    def recentre(self) -> None:
        """Translate so centroid of shape is at origin. Adjusts children too."""
        cx = np.mean(self.shape[:, 0])
        cy = np.mean(self.shape[:, 1])
        self.shape = self.shape - np.array([cx, cy])
        T = np.array([[1, 0, -cx], [0, 1, -cy]], dtype=np.float64)
        for child in self.children:
            child.transform = mul_transforms(T, child.transform)


# Leaf-level MetaTiles representing individual hat tiles
H_HAT = MetaTile(shape=HAT_OUTLINE.copy(), width=1)
H_HAT.label = "H"

H1_HAT = MetaTile(shape=HAT_OUTLINE.copy(), width=1)  # reflected
H1_HAT.label = "H1"

T_HAT = MetaTile(shape=HAT_OUTLINE.copy(), width=1)
T_HAT.label = "T"

P_HAT = MetaTile(shape=HAT_OUTLINE.copy(), width=1)
P_HAT.label = "P"

F_HAT = MetaTile(shape=HAT_OUTLINE.copy(), width=1)
F_HAT.label = "F"


def _build_h_init() -> MetaTile:
    outline = np.array([
        [0, 0], [4, 0], [4.5, HR3],
        [2.5, 5 * HR3], [1.5, 5 * HR3], [-0.5, HR3],
    ], dtype=np.float64)
    meta = MetaTile(shape=outline, width=2)

    meta.add_child(
        match_two(HAT_OUTLINE[5], HAT_OUTLINE[7], outline[5], outline[0]),
        H_HAT)
    meta.add_child(
        match_two(HAT_OUTLINE[9], HAT_OUTLINE[11], outline[1], outline[2]),
        H_HAT)
    meta.add_child(
        match_two(HAT_OUTLINE[5], HAT_OUTLINE[7], outline[3], outline[4]),
        H_HAT)
    meta.add_child(
        mul_transforms(
            make_translation(2.5, HR3),
            mul_transforms(
                np.array([[-0.5, -HR3, 0], [HR3, -0.5, 0]], dtype=np.float64),
                np.array([[0.5, 0, 0], [0, -0.5, 0]], dtype=np.float64),
            )
        ),
        H1_HAT)
    return meta


def _build_t_init() -> MetaTile:
    outline = np.array([[0, 0], [3, 0], [1.5, 3 * HR3]], dtype=np.float64)
    meta = MetaTile(shape=outline, width=2)
    meta.add_child(
        np.array([[0.5, 0, 0.5], [0, 0.5, HR3]], dtype=np.float64),
        T_HAT)
    return meta


def _build_p_init() -> MetaTile:
    outline = np.array([[0, 0], [4, 0], [3, 2*HR3], [-1, 2*HR3]], dtype=np.float64)
    meta = MetaTile(shape=outline, width=2)
    meta.add_child(
        np.array([[0.5, 0, 1.5], [0, 0.5, HR3]], dtype=np.float64),
        P_HAT)
    meta.add_child(
        mul_transforms(
            make_translation(0, 2 * HR3),
            mul_transforms(
                np.array([[0.5, HR3, 0], [-HR3, 0.5, 0]], dtype=np.float64),
                np.array([[0.5, 0, 0], [0, 0.5, 0]], dtype=np.float64),
            )
        ),
        P_HAT)
    return meta


def _build_f_init() -> MetaTile:
    outline = np.array([
        [0, 0], [3, 0], [3.5, HR3], [3, 2*HR3], [-1, 2*HR3],
    ], dtype=np.float64)
    meta = MetaTile(shape=outline, width=2)
    meta.add_child(
        np.array([[0.5, 0, 1.5], [0, 0.5, HR3]], dtype=np.float64),
        F_HAT)
    meta.add_child(
        mul_transforms(
            make_translation(0, 2 * HR3),
            mul_transforms(
                np.array([[0.5, HR3, 0], [-HR3, 0.5, 0]], dtype=np.float64),
                np.array([[0.5, 0, 0], [0, 0.5, 0]], dtype=np.float64),
            )
        ),
        F_HAT)
    return meta


H_INIT = _build_h_init()
T_INIT = _build_t_init()
P_INIT = _build_p_init()
F_INIT = _build_f_init()
