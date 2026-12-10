"""RFC 8032 section 7.1 vectors for the pure-Python Ed25519."""
import pytest

from postterra_sketchmapper import ed25519

VECTORS = [
    (  # TEST 1
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (  # TEST 2
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (  # TEST 3
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
        "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
]


@pytest.mark.parametrize("seed,pk,msg,sig", VECTORS)
def test_rfc8032_vectors(seed, pk, msg, sig):
    seed, pk, msg, sig = map(bytes.fromhex, (seed, pk, msg, sig))
    assert ed25519.public_key(seed) == pk
    assert ed25519.sign(seed, msg) == sig
    assert ed25519.verify(pk, msg, sig) is True


def test_verify_rejects_changed_message():
    seed, pk, msg, sig = map(bytes.fromhex, VECTORS[2])
    bad = bytes([msg[0] ^ 1]) + msg[1:]
    assert ed25519.verify(pk, bad, sig) is False


def test_verify_rejects_bad_lengths():
    seed, pk, msg, sig = map(bytes.fromhex, VECTORS[1])
    assert ed25519.verify(pk[:31], msg, sig) is False
    assert ed25519.verify(pk, msg, sig[:63]) is False
    assert ed25519.verify(b"", msg, b"") is False


def _small_order_points() -> list:
    """The 8 points of order dividing 8 (the identity, order 2, 4 and 8), compressed: [L]Q of random points Q."""
    import os

    found = set()
    while len(found) < 8:
        q = ed25519._decompress(os.urandom(32))
        if q is not None:
            found.add(ed25519._compress(ed25519._mul(ed25519._L, q)))
    return sorted(found)


def test_the_small_order_points_include_the_all_zero_key():
    points = _small_order_points()
    assert bytes(32) in points and (1).to_bytes(32, "little") in points  # order 4 and the identity
    assert all(ed25519._equal(ed25519._mul(8, ed25519._decompress(p)), (0, 1, 1, 0)) for p in points)


def test_verify_rejects_small_order_public_keys():
    """With a small-order key A, [k]A is often the identity, so R = [s]B 'verifies' for any message: refused."""
    import os

    for pk in _small_order_points():
        for _ in range(40):
            msg = os.urandom(16)
            s = int.from_bytes(os.urandom(32), "little") % ed25519._L
            forged = ed25519._compress(ed25519._mul(s, ed25519._G)) + s.to_bytes(32, "little")
            assert ed25519.verify(pk, msg, forged) is False, pk.hex()
            assert ed25519.verify(pk, msg, os.urandom(32) + s.to_bytes(32, "little")) is False, pk.hex()


def test_verify_rejects_s_not_below_L():
    seed, pk, msg, sig = map(bytes.fromhex, VECTORS[1])
    L = 2**252 + 27742317777372353535851937790883648493
    s = int.from_bytes(sig[32:], "little")
    bad = sig[:32] + (s + L).to_bytes(32, "little")
    assert ed25519.verify(pk, msg, bad) is False
    assert ed25519.verify(pk, msg, sig[:32] + L.to_bytes(32, "little")) is False
