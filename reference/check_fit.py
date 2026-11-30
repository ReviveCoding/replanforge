"""Compare all fitted policy model fields against the released coefficients."""
import argparse
import json
import math
from pathlib import Path

def compare(a,b,path="model"):
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError(f"Different keys in {path}")
        for k in a:
            compare(a[k],b[k],f"{path}.{k}")
    elif isinstance(a,list):
        if len(a)!=len(b):
            raise ValueError(f"Different lengths in {path}")
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            compare(x,y,f"{path}[{i}]")
    elif isinstance(a,(int,float)):
        if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9):
            raise ValueError(f"Numerical mismatch at {path}: {a} and {b}")
    elif a!=b:
        raise ValueError(f"Mismatch at {path}: {a!r} and {b!r}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("refitted",type=Path)
    args=parser.parse_args()
    a,b=args.original.read_bytes(),args.refitted.read_bytes()
    compare(json.loads(a),json.loads(b))
    print(f"All model coefficients, feature order, thresholds and action rates match. Byte-identical JSON: {a==b}")
