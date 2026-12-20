from memory_actor import *
import argparse, fcntl, hashlib


def save(path, obj):
    tmp = path.with_suffix(".temp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, path)
