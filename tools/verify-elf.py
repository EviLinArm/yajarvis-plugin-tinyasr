"""Check the ARM64 release binary and reject private build paths."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

def inspect(path):
    data = path.read_bytes()
    if data[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("expected ELF64 little endian")
    kind, machine, _, entry, phoff, _, _, _, phsize, phnum, *_ = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    if machine != 183 or kind not in (2, 3) or not entry or not phnum or phsize < 56:
        raise ValueError("expected an executable AArch64 ELF")
    interp = False
    needed = 0
    for i in range(phnum):
        segment, flags, offset, _, _, size, _, _ = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phsize)
        if segment == 3:
            interp = True
        if segment == 2:
            for pos in range(offset, offset + size, 16):
                tag, _ = struct.unpack_from("<qQ", data, pos)
                if tag == 0:
                    break
                needed += tag == 1
    if interp or needed:
        raise ValueError("ELF requires an interpreter or a shared library")
    private_home = rb"(?i)[a-z]:[\\/](?:users|documents and settings)[\\/]|/(?:home|users)/[a-z0-9_.-]+/"
    if re.search(private_home, data):
        raise ValueError("ELF contains a build machine user path")
    return {
        "file": path.name, "class": "ELF64", "encoding": "little endian", "machine": "AArch64",
        "type": "EXEC" if kind == 2 else "DYN", "interp": interp, "needed": needed,
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
    }

if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
