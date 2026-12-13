"""Self-check for the alignment maths: python test_recon.py"""
import numpy as np

from recon import pose_agreement


def rotations(n, rng):
    q = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    q[:, :, 0] *= np.linalg.det(q)[:, None]
    return q


rng = np.random.default_rng(1)
names = np.array([f"{i}.jpg" for i in range(8)])
R = rotations(8, rng)
C = rng.normal(size=(8, 3))
a = {"names": names, "R": R, "t": -np.einsum("nij,nj->ni", R, C)}

# The same cameras expressed in another world frame: x_b = scale * G x_a + shift
scale, G, shift = 3.5, rotations(1, rng)[0], np.array([1.0, -2.0, 0.5])
Cb, Rb = scale * C @ G.T + shift, R @ G.T
b = {"names": names, "R": Rb, "t": -np.einsum("nij,nj->ni", Rb, Cb)}

s, rot, t, m = pose_agreement(a, b)
assert np.isclose(s, 1 / scale) and np.allclose(rot, G.T)
assert np.allclose(s * Cb @ rot.T + t, C)
assert m["position_difference_pct"] == 0 and m["rotation_difference_deg"] < 0.01, m

b["t"] = -np.einsum("nij,nj->ni", Rb, Cb + rng.normal(size=Cb.shape))
assert pose_agreement(a, b)[3]["position_difference_pct"] > 1, "noise must show up"
print("ok")
