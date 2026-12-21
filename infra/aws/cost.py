"""Budget ledger for the experiments (cap raised from $150 to $250 on 2026-12-21): every box launched, its runtime and its cost.

    python infra/aws/cost.py add <instance-id> <experiment> [note]   # right after launch
    python infra/aws/cost.py update                                   # refresh states and stop times
    python infra/aws/cost.py report                                   # per-experiment and total cost
    python infra/aws/cost.py extra <usd> <experiment> <note>          # costs not tied to a box (storage, ...)

Cost = runtime x the zone's mean spot price over that runtime (on-demand list price for on-demand boxes)
+ root EBS (gp3, $0.08/GB-month) for the same time. Spot is billed per second, so this tracks the bill
closely; the account's credentials can't read Cost Explorer to confirm it. Writes
experiments/budget/instances.jsonl and experiments/budget/extra.jsonl.
"""

import datetime as dt
import json
import os
import sys

import boto3

for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):  # this project's keys live under GETKITE_*
    if os.environ.get("GETKITE_" + k):
        os.environ[k] = os.environ["GETKITE_" + k]

D = "experiments/budget"
INST, EXTRA = f"{D}/instances.jsonl", f"{D}/extra.jsonl"
BUDGET = 250.0
ON_DEMAND = {"g6e.xlarge": 1.861, "g6.xlarge": 0.805, "g6.2xlarge": 0.978, "c7i.8xlarge": 1.428, "c7a.8xlarge": 1.642,
             "c7i.4xlarge": 0.714, "c6i.8xlarge": 1.36, "m7i.8xlarge": 1.613, "c7i.16xlarge": 2.856}
ec2 = boto3.client("ec2", region_name="us-east-1")
now = lambda: dt.datetime.now(dt.timezone.utc)


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def write(path, rs):
    with open(path, "w") as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")


def spot_mean(itype, az, t0, t1):
    h = ec2.describe_spot_price_history(InstanceTypes=[itype], ProductDescriptions=["Linux/UNIX"], AvailabilityZone=az,
                                        StartTime=t0 - dt.timedelta(days=1), EndTime=t1)["SpotPriceHistory"]
    h = sorted(((x["Timestamp"], float(x["SpotPrice"])) for x in h))
    if not h:
        return ON_DEMAND.get(itype, 2.0)
    # time-weighted mean over [t0, t1]
    tot, last_p, cur = 0.0, h[0][1], t0
    for ts, p in h:
        if ts <= t0:
            last_p = p
            continue
        if ts >= t1:
            break
        tot += (ts - cur).total_seconds() * last_p
        cur, last_p = ts, p
    tot += (t1 - cur).total_seconds() * last_p
    return tot / max((t1 - t0).total_seconds(), 1)


def update():
    rs = rows(INST)
    for r in rs:
        if r.get("end"):
            continue
        try:
            res = ec2.describe_instances(InstanceIds=[r["id"]])["Reservations"]
            i = res[0]["Instances"][0] if res else None  # an instance terminated long ago drops out of the list
        except Exception as e:  # only a missing instance counts as gone; any other error leaves the record alone
            if "InvalidInstanceID" not in str(e):
                raise
            i = None
        st = i["State"]["Name"] if i else "gone"
        r["state"] = st
        if i:
            r["type"], r["az"] = i["InstanceType"], i["Placement"]["AvailabilityZone"]
            r["start"] = i["LaunchTime"].isoformat()
            r["spot"] = i.get("InstanceLifecycle") == "spot"
            r["gb"] = 100
        if st in ("terminated", "stopped", "gone"):
            reason = (i or {}).get("StateTransitionReason", "")
            end = None
            if "(" in reason and "GMT" in reason:
                try:
                    end = dt.datetime.strptime(reason[reason.index("(") + 1 : reason.index(" GMT")], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
                except ValueError:
                    end = None
            r["end"] = (end or now()).isoformat()
    write(INST, rs)


def cost(r):
    t0 = dt.datetime.fromisoformat(r["start"])
    t1 = dt.datetime.fromisoformat(r["end"]) if r.get("end") else now()
    hours = (t1 - t0).total_seconds() / 3600
    price = spot_mean(r["type"], r["az"], t0, t1) if r.get("spot", True) else ON_DEMAND.get(r["type"], 2.0)
    return hours, price, hours * price + hours * r.get("gb", 100) * 0.08 / 730


def report():
    update()
    by, total = {}, 0.0
    print(f"{'instance':21} {'type':12} {'experiment':22} {'hours':>6} {'$/h':>6} {'cost':>7}  state")
    for r in rows(INST):
        h, p, c = cost(r)
        total += c
        by[r["exp"]] = by.get(r["exp"], 0.0) + c
        print(f"{r['id']:21} {r.get('type', '?'):12} {r['exp']:22} {h:6.2f} {p:6.3f} {c:7.2f}  {r.get('state', '?')}")
    for e in rows(EXTRA):
        total += e["usd"]
        by[e["exp"]] = by.get(e["exp"], 0.0) + e["usd"]
        print(f"{'(extra)':21} {'':12} {e['exp']:22} {'':>6} {'':>6} {e['usd']:7.2f}  {e['note']}")
    print("\nby experiment: " + ", ".join(f"{k} ${v:.2f}" for k, v in by.items()))
    print(f"TOTAL ${total:.2f} of ${BUDGET:.0f} (remaining ${BUDGET - total:.2f})")


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "add":
        rs = rows(INST)
        rs.append({"id": sys.argv[2], "exp": sys.argv[3], "note": " ".join(sys.argv[4:]), "added": now().isoformat()})
        write(INST, rs)
        update()
    elif cmd == "extra":
        rs = rows(EXTRA)
        rs.append({"usd": float(sys.argv[2]), "exp": sys.argv[3], "note": " ".join(sys.argv[4:]), "date": now().date().isoformat()})
        write(EXTRA, rs)
    elif cmd == "update":
        update()
    else:
        report()
