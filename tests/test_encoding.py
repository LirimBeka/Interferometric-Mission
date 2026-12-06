"""Tests for the decision vector conversion (encoding.py)."""

import numpy as np
import pytest

from interferometry.encoding import decode, encode


def test_decode_uses_esa_order():
    # 2 satellites: x = [dx1, dx2, dy1, dy2, dz1, dz2, dvx1, dvx2, dvy1, dvy2, dvz1, dvz2]
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=float)
    states = decode(x, n_sats=2)
    assert states.shape == (2, 6)
    np.testing.assert_array_equal(states[0], [1, 3, 5, 7, 9, 11])   # satellite 1
    np.testing.assert_array_equal(states[1], [2, 4, 6, 8, 10, 12])  # satellite 2


def test_encode_is_inverse_of_decode():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 240)
    np.testing.assert_array_equal(encode(decode(x, 40)), x)


def test_decode_rejects_wrong_length():
    with pytest.raises(ValueError):
        decode(np.zeros(29), n_sats=5)


def test_encode_rejects_wrong_shape():
    with pytest.raises(ValueError):
        encode(np.zeros((5, 5)))
