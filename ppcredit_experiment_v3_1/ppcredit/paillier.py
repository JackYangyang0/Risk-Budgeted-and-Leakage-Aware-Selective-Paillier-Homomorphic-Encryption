from __future__ import annotations

from dataclasses import dataclass
import math
import secrets
from typing import Optional

try:
    from Crypto.Util.number import getPrime as _get_prime, inverse as _inverse
except Exception:  # fallback is useful for local smoke tests without PyCryptodome
    _get_prime = None
    _inverse = None


def invmod(a: int, m: int) -> int:
    if _inverse is not None:
        return int(_inverse(int(a), int(m)))
    return pow(int(a), -1, int(m))


def get_prime(bits: int) -> int:
    if _get_prime is not None:
        return int(_get_prime(bits))
    try:
        from sympy import randprime
    except ImportError as exc:
        raise RuntimeError(
            "需要 pycryptodome（推荐）或 sympy 来生成 Paillier 素数。"
        ) from exc
    low = 1 << (bits - 1)
    high = (1 << bits) - 1
    return int(randprime(low, high))


def lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b)


def Lfun(u: int, modulus_base: int) -> int:
    return (u - 1) // modulus_base


@dataclass
class PaillierPublicKey:
    n: int
    g: int

    @property
    def n2(self) -> int:
        return self.n * self.n

    def random_r_factor(self) -> int:
        while True:
            r = secrets.randbelow(self.n - 1) + 1
            if math.gcd(r, self.n) == 1:
                return pow(r, self.n, self.n2)

    def encode_signed(self, m: int) -> int:
        if abs(int(m)) >= self.n // 3:
            raise OverflowError("plaintext magnitude is too large for signed Paillier encoding")
        return int(m) % self.n

    def encrypt(self, m: int, r_factor: Optional[int] = None) -> int:
        """Fast g=n+1 encryption: (1+n)^m = 1 + m*n mod n^2."""
        mm = self.encode_signed(int(m))
        if r_factor is None:
            r_factor = self.random_r_factor()
        gm = (1 + mm * self.n) % self.n2
        return (gm * int(r_factor)) % self.n2

    def scalar_mul(self, c: int, k: int, inverse_cache: Optional[dict[int, int]] = None) -> int:
        """An optional cache belongs to the retained ciphertexts under this key."""
        k = int(k)
        if k >= 0:
            return pow(int(c), k, self.n2)
        if inverse_cache is None:
            return pow(invmod(int(c), self.n2), -k, self.n2)
        inverse = inverse_cache.get(c)
        if inverse is None:
            inverse = invmod(int(c), self.n2)
            inverse_cache[c] = inverse
        return pow(inverse, -k, self.n2)

    def add(self, c1: int, c2: int) -> int:
        return (int(c1) * int(c2)) % self.n2

    def grouped_sum(self, terms) -> int:
        """Signed weighted sum with a single inverse of the negative product."""
        positive = negative = 1
        has_negative = False
        for cipher, weight in terms:
            if weight < 0:
                negative = self.add(negative, self.scalar_mul(cipher, -weight))
                has_negative = True
            else:
                positive = self.add(positive, self.scalar_mul(cipher, weight))
        if has_negative:
            positive = self.add(positive, invmod(negative, self.n2))
        return positive


@dataclass
class PaillierPrivateKey:
    p: int
    q: int
    lam: int
    mu: int
    public: PaillierPublicKey
    hp: int
    hq: int
    p_inv_q: int

    def decode_signed(self, m: int) -> int:
        m = int(m) % self.public.n
        if m > self.public.n // 2:
            return m - self.public.n
        return m

    def decrypt_standard(self, c: int) -> int:
        n = self.public.n
        u = pow(int(c), self.lam, self.public.n2)
        m = (Lfun(u, n) * self.mu) % n
        return self.decode_signed(m)

    def decrypt_crt(self, c: int) -> int:
        # Fast Paillier decryption in Z_p and Z_q, then CRT recombination.
        p, q = self.p, self.q
        cp = pow(int(c), p - 1, p * p)
        cq = pow(int(c), q - 1, q * q)
        mp = (Lfun(cp, p) * self.hp) % p
        mq = (Lfun(cq, q) * self.hq) % q
        t = ((mq - mp) * self.p_inv_q) % q
        m = (mp + p * t) % self.public.n
        return self.decode_signed(m)

    def decrypt(self, c: int, use_crt: bool = True) -> int:
        return self.decrypt_crt(c) if use_crt else self.decrypt_standard(c)


@dataclass
class PaillierKeypair:
    public: PaillierPublicKey
    private: PaillierPrivateKey

    @classmethod
    def generate(cls, bits: int = 1024) -> "PaillierKeypair":
        if bits < 128:
            raise ValueError("key bits must be >= 128")
        half = bits // 2
        while True:
            p = get_prime(half)
            q = get_prime(bits - half)
            n = p * q
            if p != q and n.bit_length() == bits:
                break
        g = n + 1
        pub = PaillierPublicKey(n=n, g=g)
        lam = lcm(p - 1, q - 1)
        u = pow(g, lam, n * n)
        mu = invmod(Lfun(u, n) % n, n)

        hp = invmod(Lfun(pow(g, p - 1, p * p), p) % p, p)
        hq = invmod(Lfun(pow(g, q - 1, q * q), q) % q, q)
        p_inv_q = invmod(p, q)
        prv = PaillierPrivateKey(
            p=p, q=q, lam=lam, mu=mu, public=pub,
            hp=hp, hq=hq, p_inv_q=p_inv_q,
        )
        return cls(public=pub, private=prv)


class RandomFactorPool:
    def __init__(self, public_key: PaillierPublicKey, size: int = 0):
        self.public_key = public_key
        self._factors: list[int] = []
        if size:
            self.precompute(size)

    def precompute(self, size: int) -> None:
        for _ in range(int(size)):
            self._factors.append(self.public_key.random_r_factor())

    def pop(self) -> int:
        if self._factors:
            return self._factors.pop()
        return self.public_key.random_r_factor()

    def __len__(self) -> int:
        return len(self._factors)
