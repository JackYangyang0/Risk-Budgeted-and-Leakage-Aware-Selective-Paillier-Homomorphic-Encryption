"""Native modular exponentiation backend for the scoring measurements."""
from Crypto.Math.Numbers import Integer


def modular_power(base, exponent, modulus):
    return int(pow(Integer(base), exponent, Integer(modulus)))
