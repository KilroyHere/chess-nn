"""Package a GPU batch: build code.tgz from a git commit, upload it with the commands, presign data
downloads, and write the instance user-data.

    python infra/aws/mkphase.py <batch>[:<part>] <cmds.sh> <hours> [data names relative to pawn-experiments/data/ ...]

<batch>:<part> packages one box of a multi-box batch: its files go under <batch>_<part>/ and the box gets
PAWN_PART=<part> (the cmds file picks that box's queue with it).

Run from the repo root. The code shipped is `git archive HEAD`, so every run's registry record names a
commit that holds exactly the code it ran; a dirty training tree is refused (PAWN_ALLOW_DIRTY=1 overrides,
and the commit is then recorded with a "-dirty" suffix). Writes infra/aws/out/ (git-ignored: it holds
presigned URLs).
"""
import os
import subprocess
import sys

import boto3

(batch, _, part), cmds, hours, names = sys.argv[1].partition(":"), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
CODE = ["prep.py", "pt", "pawn"]
git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout.strip()
commit = git("rev-parse", "HEAD")
if git("status", "--porcelain", "--", *CODE):
    if os.environ.get("PAWN_ALLOW_DIRTY") != "1":
        sys.exit("training code has uncommitted changes: commit first (or PAWN_ALLOW_DIRTY=1)")
    commit += "-dirty"
O = "infra/aws/out"
os.makedirs(O, exist_ok=True)
if commit.endswith("-dirty"):
    subprocess.run(["tar", "czf", f"{O}/code.tgz", *CODE], check=True)
else:
    subprocess.run(f"git archive --format=tar HEAD {' '.join(CODE)} | gzip > {O}/code.tgz", shell=True, check=True)

s3 = boto3.client("s3", region_name="us-east-1")
B, R = "getkite-943436166711-us-east-1", "pawn-experiments/"
P = R + (f"{batch}_{part}" if part else batch) + "/"
ex = 7 * 24 * 3600 - 60  # presigned URLs from IAM user keys last at most 7 days
s3.upload_file(f"{O}/code.tgz", B, P + "code.tgz")
s3.upload_file("infra/aws/gpu_box.sh", B, P + "gpu_box.sh")
s3.upload_file(cmds, B, P + "cmds.sh")
get = lambda k: s3.generate_presigned_url("get_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
put = lambda k: s3.generate_presigned_url("put_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
env = {"CODE_URL": get(P + "code.tgz"), "RUN_URL": get(P + "gpu_box.sh"), "CMDS_URL": get(P + "cmds.sh"),
       "LOG_URL": put(P + "pawn.log"), "RES_URL": put(P + "results.tgz"), "RES_GET_URL": get(P + "results.tgz"),
       "HOURS": str(hours), "PAWN_BATCH": batch, "PAWN_PART": part, "PAWN_COMMIT": commit}
if names:
    lines = [f"data/{n} {get(R + 'data/' + n)}" for n in names]
    open(f"{O}/{batch}{part}_map.txt", "w").write("\n".join(lines) + "\n")
    s3.upload_file(f"{O}/{batch}{part}_map.txt", B, P + "map.txt")
    env["MAP_URL"] = get(P + "map.txt")
puts = os.environ.get("PAWN_PUTS", "").split()  # data files the box uploads itself (too big for results.tgz)
if puts:
    open(f"{O}/{batch}{part}_puts.txt", "w").write("".join(f"{n} {put(R + 'data/' + n)}\n" for n in puts))
    s3.upload_file(f"{O}/{batch}{part}_puts.txt", B, P + "puts.txt")
    env["PUTS_URL"] = get(P + "puts.txt")
ud = "#!/bin/bash\n" + "".join(f"export {k}='{v}'\n" for k, v in env.items()) + 'curl -sf "$RUN_URL" -o /root/run.sh && bash /root/run.sh\n'
open(f"{O}/userdata_{batch}{part}.sh", "w").write(ud)
print(f"{O}/userdata_{batch}{part}.sh ({len(ud)} bytes), {len(names)} data files, commit {commit[:12]}")
