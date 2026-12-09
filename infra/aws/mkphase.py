"""Package a GPU phase: upload code + commands, presign data downloads, write user-data.

    python aws/mkphase.py <phase> <cmds.sh> <hours> [data names relative to pawn-experiments/data/ ...]
"""
import sys

import boto3

phase, cmds, hours, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
s3 = boto3.client("s3", region_name="us-east-1")
B, R = "getkite-943436166711-us-east-1", "pawn-experiments/"
P = R + phase + "/"
ex = 7 * 24 * 3600 - 60  # presigned URLs from IAM user keys last at most 7 days
s3.upload_file("aws/code.tgz", B, P + "code.tgz")
s3.upload_file("aws/gpu_box.sh", B, P + "gpu_box.sh")
s3.upload_file(cmds, B, P + "cmds.sh")
get = lambda k: s3.generate_presigned_url("get_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
put = lambda k: s3.generate_presigned_url("put_object", {"Bucket": B, "Key": k}, ExpiresIn=ex)
env = {"CODE_URL": get(P + "code.tgz"), "RUN_URL": get(P + "gpu_box.sh"), "CMDS_URL": get(P + "cmds.sh"),
       "LOG_URL": put(P + "pawn.log"), "RES_URL": put(P + "results.tgz"), "RES_GET_URL": get(P + "results.tgz"),
       "HOURS": str(hours)}
if names:
    lines = [f"data/{n} {get(R + 'data/' + n)}" for n in names]
    open(f"aws/{phase}_map.txt", "w").write("\n".join(lines) + "\n")
    s3.upload_file(f"aws/{phase}_map.txt", B, P + "map.txt")
    env["MAP_URL"] = get(P + "map.txt")
ud = "#!/bin/bash\n" + "".join(f"export {k}='{v}'\n" for k, v in env.items()) + 'curl -sf "$RUN_URL" -o /root/run.sh && bash /root/run.sh\n'
open(f"aws/userdata_{phase}.sh", "w").write(ud)
print(f"aws/userdata_{phase}.sh ({len(ud)} bytes), {len(names)} data files")
