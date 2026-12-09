"""Package and print user-data for the line-data prep box (infra/aws/prep_lines_box.sh).

    python infra/aws/mkprep_lines.py <n_shards>     # from the repo root; writes infra/aws/out/userdata_prep_lines.sh

Shards are data/lichess_l/{val,train_000..}.npz; the old Phase 2 shards with the same names are presigned for
the position check. Code shipped is `git archive HEAD` (prep.py and the pawn package it imports).
"""
import subprocess
import sys

import boto3

n = int(sys.argv[1])
O = "infra/aws/out"
subprocess.run(f"mkdir -p {O} && git archive --format=tar HEAD prep.py pawn | gzip > {O}/prep_code.tgz", shell=True, check=True)
s3 = boto3.client("s3", region_name="us-east-1")
B, R = "getkite-943436166711-us-east-1", "pawn-experiments/"
P = R + "prep_lines/"
ex = 7 * 24 * 3600 - 60
s3.upload_file(f"{O}/prep_code.tgz", B, P + "code.tgz")
s3.upload_file("infra/aws/prep_lines_box.sh", B, P + "prep_lines_box.sh")
names = ["val.npz"] + [f"train_{i:03d}.npz" for i in range(n)]
lines = [f"put lichess_l/{x} " + s3.generate_presigned_url("put_object", {"Bucket": B, "Key": R + "data/lichess_l/" + x}, ExpiresIn=ex) for x in names]
lines += [f"get lichess/{x} " + s3.generate_presigned_url("get_object", {"Bucket": B, "Key": R + "data/lichess/" + x}, ExpiresIn=ex) for x in names]
open(f"{O}/prep_lines_map.txt", "w").write("\n".join(lines) + "\n")
s3.upload_file(f"{O}/prep_lines_map.txt", B, P + "map.txt")
get = lambda k: s3.generate_presigned_url("get_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
env = {"CODE_URL": get(P + "code.tgz"), "MAP_URL": get(P + "map.txt"), "MAX": str(n * 2_000_000),
       "LOG_URL": s3.generate_presigned_url("put_object", {"Bucket": B, "Key": P + "pawn.log"}, ExpiresIn=ex)}
ud = "#!/bin/bash\n" + "".join(f"export {k}='{v}'\n" for k, v in env.items())
ud += 'curl -sf "' + get(P + "prep_lines_box.sh") + '" -o /root/run.sh && bash /root/run.sh\n'
open(f"{O}/userdata_prep_lines.sh", "w").write(ud)
print(f"{O}/userdata_prep_lines.sh ({len(ud)} bytes), {len(names)} shards")
