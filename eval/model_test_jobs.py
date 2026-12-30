"""Splits the request into jobs that run at the same time, one machine each."""
import json
from pathlib import Path

req = json.loads(Path(__file__).with_name("model_test_request.json").read_text(encoding="utf-8"))
jobs = []
for v in req["variants"]:
    for i in range(req.get("shards", 1)):
        jobs.append(dict(id=f"{v['name']}-{i + 1}".replace(":", "_"), variant=v["name"], model=v["model"],
                         settings=v.get("settings", []), shard=i, shards=req.get("shards", 1), questions=req["questions"],
                         papers=req["papers"], writing=bool(req.get("writing")) and i == 0))
print("jobs=" + json.dumps(jobs))
