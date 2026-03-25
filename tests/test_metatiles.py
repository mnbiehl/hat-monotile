"""Tests for metatiles.py — MetaTile class and H/T/P/F init definitions."""

import numpy as np
import pytest

from hat_monotile.metatiles import (
    Child,
    MetaTile,
    H_HAT, H1_HAT, T_HAT, P_HAT, F_HAT,
    H_INIT, T_INIT, P_INIT, F_INIT,
    construct_patch,
    construct_metatiles,
)


class TestMetaTile:
    def test_creation(self):
        shape = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        mt = MetaTile(shape=shape, width=1)
        assert mt.shape.shape == (3, 2)
        assert mt.width == 1
        assert mt.children == []

    def test_add_child(self):
        shape = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        parent = MetaTile(shape=shape, width=2)
        child_geom = MetaTile(shape=shape.copy(), width=1)
        T = np.eye(2, 3)
        parent.add_child(T, child_geom)
        assert len(parent.children) == 1
        assert isinstance(parent.children[0], Child)

    def test_eval_child(self):
        shape = np.array([[0, 0], [2, 0], [1, 2]], dtype=np.float64)
        parent = MetaTile(shape=shape, width=2)
        child_geom = MetaTile(shape=np.array([[0, 0], [1, 0]], dtype=np.float64), width=1)
        # Identity transform — child vertex 0 should map to [0, 0]
        T = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
        parent.add_child(T, child_geom)
        result = parent.eval_child(0, 0)
        np.testing.assert_allclose(result, [0, 0])

    def test_recentre(self):
        shape = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float64)
        mt = MetaTile(shape=shape, width=1)
        mt.recentre()
        cx = np.mean(mt.shape[:, 0])
        cy = np.mean(mt.shape[:, 1])
        assert abs(cx) < 1e-10
        assert abs(cy) < 1e-10


class TestHatLabels:
    def test_labels(self):
        assert H_HAT.label == "H"
        assert H1_HAT.label == "H1"
        assert T_HAT.label == "T"
        assert P_HAT.label == "P"
        assert F_HAT.label == "F"

    def test_hat_shapes(self):
        for hat in (H_HAT, H1_HAT, T_HAT, P_HAT, F_HAT):
            assert hat.shape.shape == (13, 2)
            assert hat.width == 1
            assert hat.children == []


class TestHInit:
    def test_child_count(self):
        assert len(H_INIT.children) == 4

    def test_outline_vertices(self):
        assert H_INIT.shape.shape == (6, 2)

    def test_width(self):
        assert H_INIT.width == 2


class TestTInit:
    def test_child_count(self):
        assert len(T_INIT.children) == 1

    def test_outline_vertices(self):
        assert T_INIT.shape.shape == (3, 2)

    def test_width(self):
        assert T_INIT.width == 2


class TestPInit:
    def test_child_count(self):
        assert len(P_INIT.children) == 2

    def test_outline_vertices(self):
        assert P_INIT.shape.shape == (4, 2)

    def test_width(self):
        assert P_INIT.width == 2


class TestFInit:
    def test_child_count(self):
        assert len(F_INIT.children) == 2

    def test_outline_vertices(self):
        assert F_INIT.shape.shape == (5, 2)

    def test_width(self):
        assert F_INIT.width == 2


class TestConstructPatch:
    def test_construct_patch_has_29_children(self):
        patch = construct_patch(H_INIT, T_INIT, P_INIT, F_INIT)
        assert len(patch.children) == 29


class TestConstructMetatiles:
    def test_construct_metatiles_returns_four(self):
        patch = construct_patch(H_INIT, T_INIT, P_INIT, F_INIT)
        new_H, new_T, new_P, new_F = construct_metatiles(patch)
        assert len(new_H.children) == 10
        assert len(new_T.children) == 1
        assert len(new_P.children) == 5
        assert len(new_F.children) == 6

    def test_construct_metatiles_new_h_has_6_vertex_outline(self):
        patch = construct_patch(H_INIT, T_INIT, P_INIT, F_INIT)
        new_H, _, _, _ = construct_metatiles(patch)
        assert new_H.shape.shape[0] == 6

    def test_two_levels_of_substitution(self):
        """Verify we can apply substitution twice without errors."""
        h, t, p, f = H_INIT, T_INIT, P_INIT, F_INIT
        patch = construct_patch(h, t, p, f)
        h2, t2, p2, f2 = construct_metatiles(patch)
        patch2 = construct_patch(h2, t2, p2, f2)
        h3, t3, p3, f3 = construct_metatiles(patch2)
        assert len(h3.children) == 10
