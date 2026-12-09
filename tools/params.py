import sys; sys.path.insert(0, sys.argv[1])
from pawn.model import Config, Pawn, count_params
C = {
 'base':        dict(),
 'rel':         dict(rel_bias=True),
 'rel_gab8':    dict(rel_bias=True, gab_templates=8),
 'h8':          dict(heads=8),
 'mlp1_d112':   dict(mlp_mult=1.0, dim=112),
 'mlp1_d116':   dict(mlp_mult=1.0, dim=116),
 'relonly_d104':dict(rel_bias=True, gab=False, dim=104),
 'relonly_d108':dict(rel_bias=True, gab=False, dim=108),
}
for k,v in C.items(): print(f"{k:14s} {count_params(Pawn(Config(**v))):>9,}")
