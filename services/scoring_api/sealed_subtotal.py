"""AES-GCM subtotal for one provisioned provider/decryptor key and one writer."""
import json
from threading import Lock

from Crypto.Cipher import AES

WIRE_CHARS = 2 * (12 + 16 + 16)


def associated_data(key_id, purpose, model_id, submission_id, record_id):
    return json.dumps(['sealed-subtotal-v1', key_id, purpose, model_id, submission_id, record_id],
                      separators=(',', ':'), ensure_ascii=True).encode('ascii')


class SubtotalSealer:
    """Own the nonce counter for the full lifetime of a fresh, single-writer key."""
    def __init__(self, fresh_key):
        if len(fresh_key) != 32:
            raise ValueError('AES-256 needs a 32-byte key')
        self.key = fresh_key
        self.counter = 0
        self.lock = Lock()

    def seal(self, value, aad):
        with self.lock:
            nonce = self.counter.to_bytes(12, 'big')
            self.counter += 1
        cipher = AES.new(self.key, AES.MODE_GCM, nonce=nonce, mac_len=16)
        cipher.update(aad)
        ciphertext, tag = cipher.encrypt_and_digest(value.to_bytes(16, 'big', signed=True))
        return (nonce + ciphertext + tag).hex()


def open_subtotal(key, wire, aad):
    raw = bytes.fromhex(wire)
    cipher = AES.new(key, AES.MODE_GCM, nonce=raw[:12], mac_len=16)
    cipher.update(aad)
    return int.from_bytes(cipher.decrypt_and_verify(raw[12:28], raw[28:]), 'big', signed=True)
