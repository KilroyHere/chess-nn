"""Package a DAgger CPU round: code, model, presigned output PUTs -> infra/aws/out/userdata_<phase>.sh

    python infra/aws/mkdagger.py <phase> <prefix> <model path without ext, or sf> [positions] [nodes] [hours]

Outputs land in pawn-experiments/data/dagger/<prefix>_*.
"""
import io
import sys
import tarfile

import os
import subprocess

import boto3

for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
    if os.environ.get("GETKITE_" + k):
        os.environ[k] = os.environ["GETKITE_" + k]
O = "infra/aws/out"
os.makedirs(O, exist_ok=True)
subprocess.run(f"git archive --format=tar HEAD prep.py pt pawn | gzip > {O}/code.tgz", shell=True, check=True)

phase, prefix, model = sys.argv[1], sys.argv[2], sys.argv[3]
positions = sys.argv[4] if len(sys.argv) > 4 else "2000000"
nodes = sys.argv[5] if len(sys.argv) > 5 else "75000"
hours = sys.argv[6] if len(sys.argv) > 6 else "3"
s3 = boto3.client("s3", region_name="us-east-1")
B, R = "getkite-943436166711-us-east-1", "pawn-experiments/"
P = R + phase + "/"
ex = 7 * 24 * 3600 - 60
gen = "sf" if model == "sf" else "model"  # model "sf": Stockfish self-play positions instead of the model's games
if gen == "model":
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(model + ".safetensors", "model.safetensors")
        t.add(model + ".json", "model.json")
    s3.put_object(Bucket=B, Key=P + "model.tgz", Body=buf.getvalue())
s3.upload_file(f"{O}/code.tgz", B, P + "code.tgz")
s3.upload_file("infra/aws/dagger_cpu_box.sh", B, P + "run.sh")
get = lambda k: s3.generate_presigned_url("get_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
put = lambda k: s3.generate_presigned_url("put_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
names = [f"{prefix}_val.npz"] + [f"{prefix}_{i:03d}.npz" for i in range(20)] + [f"{prefix}_evals.jsonl.gz", f"{prefix}_fens.txt.gz"]
s3.put_object(Bucket=B, Key=P + "puts.txt", Body="".join(f"{n} {put(R + 'data/dagger/' + n)}\n" for n in names).encode())
s3.put_object(Bucket=B, Key=P + "gets.txt", Body="".join(f"{n} {get(R + 'data/dagger/' + n)}\n" for n in names).encode())
env = {"GETS_URL": get(P + "gets.txt"), "CODE_URL": get(P + "code.tgz"), "MODEL_URL": get(P + "model.tgz") if gen == "model" else "", "GEN": gen, "RUN_URL": get(P + "run.sh"), "PUTS_URL": get(P + "puts.txt"),
       "LOG_URL": put(P + "pawn.log"), "PREFIX": prefix, "POSITIONS": positions, "NODES": nodes, "HOURS": hours}
ud = "#!/bin/bash\n" + "".join(f"export {k}='{v}'\n" for k, v in env.items()) + 'curl -sf "$RUN_URL" -o /root/run.sh && bash /root/run.sh\n'
open(f"{O}/userdata_{phase}.sh", "w").write(ud)
print(f"{O}/userdata_{phase}.sh: {prefix}, {positions} positions, {nodes} nodes, {hours}h cap")
