"""Shared checkpoint helpers.
A new simulator episode begins on process restart. The original run stays immutable.
"""

from fit import *
import subprocess, math, shutil


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)
