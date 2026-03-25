import numpy as np
import pytest
from hat_monotile.geometry import (
    HR3,
    IDENTITY,
    HAT_OUTLINE,
    hex_pt,
    transform_pt,
    mul_transforms,
    inv_transform,
    make_rotation,
    make_translation,
    match_seg,
    match_two,
    rot_about,
    intersect,
)


def test_hex_pt_origin():
    result = hex_pt(0, 0)
    np.testing.assert_allclose(result, [0.0, 0.0])


def test_hex_pt_unit_x():
    result = hex_pt(1, 0)
    np.testing.assert_allclose(result, [1.0, 0.0])


def test_hex_pt_diagonal():
    result = hex_pt(-1, -1)
    np.testing.assert_allclose(result, [-1.5, -HR3])


def test_hr3_value():
    assert abs(HR3 - np.sqrt(3) / 2) < 1e-12


def test_hat_outline_count():
    assert HAT_OUTLINE.shape == (13, 2)


def test_hat_outline_first_vertex():
    np.testing.assert_allclose(HAT_OUTLINE[0], [0.0, 0.0])


def test_hat_outline_vertex4():
    # hex_pt(2, -1) = (2 + 0.5*(-1), HR3*(-1)) = (1.5, -HR3)
    np.testing.assert_allclose(HAT_OUTLINE[4], [1.5, -HR3])


def test_identity_transform():
    p = np.array([3.0, 5.0])
    result = transform_pt(IDENTITY, p)
    np.testing.assert_allclose(result, p)


def test_make_translation():
    T = make_translation(2.0, 3.0)
    p = np.array([1.0, 1.0])
    result = transform_pt(T, p)
    np.testing.assert_allclose(result, [3.0, 4.0])


def test_make_rotation_90():
    R = make_rotation(np.pi / 2)
    p = np.array([1.0, 0.0])
    result = transform_pt(R, p)
    np.testing.assert_allclose(result, [0.0, 1.0], atol=1e-12)


def test_mul_transforms_composition():
    T1 = make_translation(1.0, 0.0)
    T2 = make_translation(0.0, 2.0)
    composed = mul_transforms(T2, T1)
    p = np.array([0.0, 0.0])
    result = transform_pt(composed, p)
    np.testing.assert_allclose(result, [1.0, 2.0])


def test_inv_transform_roundtrip():
    R = make_rotation(0.7)
    T = make_translation(3.0, -1.0)
    M = mul_transforms(T, R)
    M_inv = inv_transform(M)
    composed = mul_transforms(M_inv, M)
    np.testing.assert_allclose(composed, IDENTITY, atol=1e-12)


def test_match_seg_maps_origin_to_p():
    p = np.array([1.0, 2.0])
    q = np.array([4.0, 6.0])
    M = match_seg(p, q)
    result = transform_pt(M, np.array([0.0, 0.0]))
    np.testing.assert_allclose(result, p, atol=1e-12)


def test_match_seg_maps_unit_to_q():
    p = np.array([1.0, 2.0])
    q = np.array([4.0, 6.0])
    M = match_seg(p, q)
    result = transform_pt(M, np.array([1.0, 0.0]))
    np.testing.assert_allclose(result, q, atol=1e-12)


def test_match_two():
    p1 = np.array([0.0, 0.0])
    q1 = np.array([1.0, 0.0])
    p2 = np.array([3.0, 1.0])
    q2 = np.array([5.0, 1.0])
    M = match_two(p1, q1, p2, q2)
    np.testing.assert_allclose(transform_pt(M, p1), p2, atol=1e-12)
    np.testing.assert_allclose(transform_pt(M, q1), q2, atol=1e-12)
