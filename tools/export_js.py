"""Pack Pawn weights as float16 + a JSON manifest for the browser engine."""
import json, sys
import numpy as np
from safetensors.torch import load_file
src, dst = sys.argv[1:3]
w = load_file(src + ".safetensors"); cfg = json.load(open(src + ".json"))
parts, man, off = [], {}, 0
for k in sorted(w):
    if k.startswith(("aq.", "ak.")): continue
    a = w[k].float().numpy().astype(np.float16).ravel()
    man[k] = [off, list(w[k].shape)]; parts.append(a); off += a.size
open(dst + ".bin", "wb").write(np.concatenate(parts).tobytes())
json.dump({"config": cfg, "tensors": man}, open(dst + ".json", "w"))
print(dst, off, "params")
