"""Minimal reader for ChessBench .bag files: records, then int64 end offsets, then the index start."""
import struct
import numpy as np

def read_bag(path):
    data = open(path, "rb").read()
    (start,) = struct.unpack("<Q", data[-8:])
    ends = np.frombuffer(data[start:-8] if False else data[start:], dtype="<i8")
    starts = np.concatenate([[0], ends[:-1]])
    return data, starts, ends

def varint(b, i):
    s = r = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s
        if c < 0x80: return r, i
        s += 7

def decode_av(rec):
    """Beam TupleCoder(StrUtf8, StrUtf8, Float): length-prefixed fen, length-prefixed move, big-endian double."""
    n, i = varint(rec, 0); fen = rec[i:i + n].decode(); i += n
    n, i = varint(rec, i); mv = rec[i:i + n].decode(); i += n
    return fen, mv, struct.unpack(">d", rec[i:i + 8])[0]
