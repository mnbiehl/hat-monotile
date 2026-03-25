"""Tests for metatiles.py — MetaTile class and H/T/P/F init definitions."""

import numpy as np
import pytest

from hat_monotile.metatiles import (
    Child,
    MetaTile,
    H_HAT, H1_HAT, T_HAT, P_HAT, F_HAT,
    H_INIT, T_INIT, P_INIT, F_INIT,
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
