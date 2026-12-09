"""Export PyTorch-trained Pawn weights for the MLX model (pawn/model.py).

The two models share parameter names and shapes. MLX's Config has no q_head, so the
q-head weights (aq.*, ak.*) and that config key are dropped. Head padding (--pad-heads)
is a speed trick inside attention and leaves no trace in the weights.

    python -m pt.export_mlx out/final weights/pawn-v2
"""

import json
import sys

from safetensors.numpy import save_file
from safetensors.torch import load_file

MLX_KEYS = {"dim", "layers", "heads", "mlp_mult", "gab", "gab_pool", "gab_hidden", "gab_templates",
            "policy_dim", "value_dim", "rel_bias"}


def export(src: str, dst: str):
    w = load_file(src + ".safetensors")
    w = {k: v.float().numpy() for k, v in w.items() if not k.startswith(("aq.", "ak."))}
    with open(src + ".json") as f:
        cfg = json.load(f)
    dropped = sorted(set(cfg) - MLX_KEYS)
    cfg = {k: v for k, v in cfg.items() if k in MLX_KEYS}
    save_file(w, dst + ".safetensors")
    with open(dst + ".json", "w") as f:
        json.dump(cfg, f)
    print(f"wrote {dst}.safetensors ({len(w)} tensors), {dst}.json; dropped config keys {dropped}")


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
