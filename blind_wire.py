"""Bounded numeric-only IPC. Buffer NPY packets away from non-seekable pipes."""
import io
import struct
import numpy as np

LIMIT = 64*1024*1024


def send(stream,x):
    mem = io.BytesIO()
    np.save(mem,np.ascontiguousarray(x),allow_pickle=False)
    length = mem.tell()
    if length>LIMIT:
        raise ValueError('Oversized packet')
    stream.write(struct.pack('<Q',length))
    stream.write(mem.getbuffer())
    stream.flush()


def exact(stream,n):
    data = bytearray()
    while len(data)<n:
        piece = stream.read(n-len(data))
        if not piece:
            raise EOFError('Short packet')
        data.extend(piece)
    return data


def read(stream):
    n, = struct.unpack('<Q',exact(stream,8))
    if n>LIMIT:
        raise ValueError('Oversized packet')
    a = np.load(io.BytesIO(exact(stream,n)),allow_pickle=False)
    if not np.isfinite(a).all():
        raise ValueError('Non-finite protocol value')
    return a
