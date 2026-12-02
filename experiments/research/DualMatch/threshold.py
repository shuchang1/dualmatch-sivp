"""Schema 2 independently checks every dual inequality and every matched cost."""
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

MAX_COST = 4096 * 255**2


class InequalityFailure(ValueError):
    pass


class ThresholdVerifier:
    def __init__(self, cache):
        cache.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).with_suffix(".cpp")
        flags = ["g++", "-std=c++17", "-O3", "-mavx2", "-shared", "-fPIC"]
        compiler = subprocess.check_output(["g++","--version"], timeout=10)
        token = hashlib.sha256(source.read_bytes()+str(flags).encode()+compiler).hexdigest()
        lib = cache / f"threshold-{token}.so"
        if not lib.exists():
            temp = cache / f".threshold-{token}-{os.getpid()}.tmp"
            subprocess.run([*flags,str(source),"-o",str(temp)], check=True, timeout=60)
            temp.replace(lib)
        self.library = str(lib)
        self.native = ctypes.CDLL(str(lib)).check_thresholds
        pointer = ctypes.c_void_p
        self.native.argtypes = (pointer,pointer,ctypes.c_int,pointer,pointer,pointer,ctypes.c_int)
        self.native.restype = ctypes.c_int64

    def verify(self, cert, *, partial=True, strict=False):
        if int(cert["schema"]) != 2:
            raise ValueError("Unsupported certificate schema")
        a, b = np.asarray(cert["a"]), np.asarray(cert["b"])
        if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (64,64) or a.dtype!=np.uint8 or b.dtype!=np.uint8:
            raise ValueError("Expected equal canonical byte patches")
        n = len(a)
        if not 1<=n<=min(np.iinfo(np.int32).max,np.iinfo(np.int64).max//(2*MAX_COST)):
            raise ValueError("Unsupported assignment size")
        p = np.asarray(cert["assignment"])
        if p.shape!=(n,) or not np.issubdtype(p.dtype,np.integer) or not np.array_equal(np.sort(p),np.arange(n)):
            raise ValueError("Expected a permutation")
        vectors = []
        for name in ("u","v"):
            value=np.asarray(cert[name])
            if value.shape!=(n,) or not np.issubdtype(value.dtype,np.integer) or any(abs(int(x))>n*MAX_COST for x in value):
                raise ValueError("Invalid potential vector")
            vectors.append(np.ascontiguousarray(value,dtype=np.int64))
        a=np.ascontiguousarray(a)
        b=np.ascontiguousarray(b)
        p=np.ascontiguousarray(p,dtype=np.int64)
        u,v=vectors
        pointer=lambda x:x.ctypes.data
        work=self.native(pointer(a),pointer(b),n,pointer(p),pointer(u),pointer(v),2 if strict else int(partial))
        if work<0:
            raise InequalityFailure("Failed a dual inequality or selected-edge equality")
        return {"verified":True,"objective":sum(map(int,u))+sum(map(int,v)),
                "pixel_pairs":int(work),"full_pixel_pairs":n*n*4096}
