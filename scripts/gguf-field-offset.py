#!/usr/bin/env python3
"""Report where a GGUF metadata field lives, so a value can be rewritten in place.

Why this exists: ISTA's GSQ-RCO quants ship as "-00001-of-00002.gguf" with no part 2
on the Hub, and llama.cpp refuses to load a split file whose second shard is absent.
Renaming fails too, because split.count lives in the GGUF header, not the filename.
If every weight tensor is already in part 1, rewriting split.count to 1 (and split.no
to 0, which it already is) turns the file into a legal single-file model without
downloading the 21.76 GB n-gram table that ISTA used as its second shard.

Same-width uint rewrite only: the file length never changes.
"""
from __future__ import annotations

import struct
import sys

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FIXED = {
    T_U8: ("<B", 1), T_I8: ("<b", 1), T_U16: ("<H", 2), T_I16: ("<h", 2),
    T_U32: ("<I", 4), T_I32: ("<i", 4), T_F32: ("<f", 4), T_BOOL: ("<?", 1),
    T_U64: ("<Q", 8), T_I64: ("<q", 8), T_F64: ("<d", 8),
}


def main(argv: list[str]) -> int:
    path = argv[0]
    want = set(argv[1:]) or {"split.count", "split.no"}
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise SystemExit(f"not a GGUF file: magic={magic!r}")
        version = struct.unpack("<I", fh.read(4))[0]
        tensor_count = struct.unpack("<Q", fh.read(8))[0]
        kv_count = struct.unpack("<Q", fh.read(8))[0]
        pos = 24
        print(f"gguf v{version} tensors={tensor_count} kv={kv_count}")

        def read_str() -> str:
            nonlocal pos
            n = struct.unpack("<Q", fh.read(8))[0]
            pos += 8
            raw = fh.read(n)
            pos += n
            return raw.decode("utf-8", "replace")

        def skip_value(t: int) -> None:
            nonlocal pos
            if t in FIXED:
                size = FIXED[t][1]
                fh.seek(size, 1)
                pos += size
            elif t == T_STR:
                n = struct.unpack("<Q", fh.read(8))[0]
                fh.seek(n, 1)
                pos += 8 + n
            elif t == T_ARR:
                et = struct.unpack("<I", fh.read(4))[0]
                n = struct.unpack("<Q", fh.read(8))[0]
                pos += 12
                for _ in range(n):
                    skip_value(et)
            else:
                raise SystemExit(f"unknown value type {t} at offset {pos}")

        for _ in range(kv_count):
            key = read_str()
            vt = struct.unpack("<I", fh.read(4))[0]
            pos += 4
            if key in want:
                if vt in FIXED:
                    # value starts immediately after the type tag
                    value_pos = pos
                    fmt, size = FIXED[vt]
                    raw = fh.read(size)
                    pos += size
                    value = struct.unpack(fmt, raw)[0]
                    print(f"{key}: type_id={vt} width={size} value_offset={value_pos} value={value}")
                else:
                    print(f"{key}: non-scalar type_id={vt} (cannot rewrite in place)")
                    skip_value(vt)
            else:
                skip_value(vt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
