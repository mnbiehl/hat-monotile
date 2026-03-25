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
    IDENTITY,
    transform_pt,
    mul_transforms,
    make_translation,
    make_rotation,
    match_two,
    match_seg,
    rot_about,
    intersect,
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


def construct_patch(
    H: MetaTile, T: MetaTile, P: MetaTile, F: MetaTile,
) -> MetaTile:
    """Build a 29-child patch by placing metatiles using edge-matching rules.

    Ported from hatviz constructPatch().
    """
    rules: list[list] = [
        ["H"],
        [0, 0, "P", 2],
        [1, 0, "H", 2],
        [2, 0, "P", 2],
        [3, 0, "H", 2],
        [4, 4, "P", 2],
        [0, 4, "F", 3],
        [2, 4, "F", 3],
        [4, 1, 3, 2, "F", 0],
        [8, 3, "H", 0],
        [9, 2, "P", 0],
        [10, 2, "H", 0],
        [11, 4, "P", 2],
        [12, 0, "H", 2],
        [13, 0, "F", 3],
        [14, 2, "F", 1],
        [15, 3, "H", 4],
        [8, 2, "F", 1],
        [17, 3, "H", 0],
        [18, 2, "P", 0],
        [19, 2, "H", 2],
        [20, 4, "F", 3],
        [20, 0, "P", 2],
        [22, 0, "H", 2],
        [23, 4, "F", 3],
        [23, 0, "F", 3],
        [16, 0, "P", 2],
        [9, 4, 0, 2, "T", 2],
        [4, 0, "F", 3],
    ]

    shapes = {"H": H, "T": T, "P": P, "F": F}
    ret = MetaTile(shape=np.zeros((0, 2)), width=H.width)

    for r in rules:
        if len(r) == 1:
            ret.add_child(IDENTITY.copy(), shapes[r[0]])
        elif len(r) == 4:
            child_idx, vert_idx, shape_name, new_vert_idx = r
            poly = ret.children[child_idx].geom.shape
            T_mat = ret.children[child_idx].transform
            P_pt = transform_pt(T_mat, poly[(vert_idx + 1) % len(poly)])
            Q_pt = transform_pt(T_mat, poly[vert_idx])
            nshp = shapes[shape_name]
            npoly = nshp.shape
            ret.add_child(
                match_two(
                    npoly[new_vert_idx],
                    npoly[(new_vert_idx + 1) % len(npoly)],
                    P_pt,
                    Q_pt,
                ),
                nshp,
            )
        else:
            idx_p, vert_p, idx_q, vert_q, shape_name, new_vert_idx = r
            ch_p = ret.children[idx_p]
            ch_q = ret.children[idx_q]
            P_pt = transform_pt(ch_q.transform, ch_q.geom.shape[vert_q])
            Q_pt = transform_pt(ch_p.transform, ch_p.geom.shape[vert_p])
            nshp = shapes[shape_name]
            npoly = nshp.shape
            ret.add_child(
                match_two(
                    npoly[new_vert_idx],
                    npoly[(new_vert_idx + 1) % len(npoly)],
                    P_pt,
                    Q_pt,
                ),
                nshp,
            )

    return ret


def construct_metatiles(
    patch: MetaTile,
) -> tuple[MetaTile, MetaTile, MetaTile, MetaTile]:
    """Extract new H, T, P, F metatiles from the patch (one substitution level).

    Ported from hatviz constructMetatiles().
    """
    bps1 = patch.eval_child(8, 2)
    bps2 = patch.eval_child(21, 2)
    rbps = transform_pt(rot_about(bps1, -2.0 * np.pi / 3.0), bps2)

    p72 = patch.eval_child(7, 2)
    p252 = patch.eval_child(25, 2)

    llc = intersect(bps1, rbps, patch.eval_child(6, 2), p72)
    w = patch.eval_child(6, 2) - llc

    # New H outline
    new_H_outline = [llc, bps1]
    w = transform_pt(make_rotation(-np.pi / 3), w)
    new_H_outline.append(new_H_outline[1] + w)
    new_H_outline.append(patch.eval_child(14, 2))
    w = transform_pt(make_rotation(-np.pi / 3), w)
    new_H_outline.append(new_H_outline[3] - w)
    new_H_outline.append(patch.eval_child(6, 2))

    new_H = MetaTile(
        shape=np.array(new_H_outline, dtype=np.float64),
        width=patch.width * 2,
    )
    for ch_idx in [0, 9, 16, 27, 26, 6, 1, 8, 10, 15]:
        new_H.add_child(
            patch.children[ch_idx].transform.copy(),
            patch.children[ch_idx].geom,
        )

    # New P outline
    new_P_outline = [p72, p72 + (bps1 - llc), bps1, llc]
    new_P = MetaTile(
        shape=np.array(new_P_outline, dtype=np.float64),
        width=patch.width * 2,
    )
    for ch_idx in [7, 2, 3, 4, 28]:
        new_P.add_child(
            patch.children[ch_idx].transform.copy(),
            patch.children[ch_idx].geom,
        )

    # New F outline
    new_F_outline = [
        bps2,
        patch.eval_child(24, 2),
        patch.eval_child(25, 0),
        p252,
        p252 + (llc - bps1),
    ]
    new_F = MetaTile(
        shape=np.array(new_F_outline, dtype=np.float64),
        width=patch.width * 2,
    )
    for ch_idx in [21, 20, 22, 23, 24, 25]:
        new_F.add_child(
            patch.children[ch_idx].transform.copy(),
            patch.children[ch_idx].geom,
        )

    # New T outline
    AAA = new_H_outline[2]
    BBB = new_H_outline[1] + (new_H_outline[4] - new_H_outline[5])
    CCC = transform_pt(rot_about(BBB, -np.pi / 3), AAA)
    new_T_outline = [BBB, CCC, AAA]
    new_T = MetaTile(
        shape=np.array(new_T_outline, dtype=np.float64),
        width=patch.width * 2,
    )
    new_T.add_child(
        patch.children[11].transform.copy(),
        patch.children[11].geom,
    )

    new_H.recentre()
    new_P.recentre()
    new_F.recentre()
    new_T.recentre()

    return new_H, new_T, new_P, new_F
