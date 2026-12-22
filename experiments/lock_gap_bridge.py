"""Require a common development setting across three fixed baseline seeds."""
import argparse
import json
from pathlib import Path

SEEDS=(41,73,109)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev",type=Path,nargs=3)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rounds=[json.loads(x.read_text()) for x in a.dev]
    if sorted(r["seed"] for r in rounds)!=list(SEEDS) or any(r["dev_ids"]!=rounds[0]["dev_ids"] for r in rounds):
        raise ValueError("Expected the three baseline seeds and identical dev inputs")
    common=set.intersection(*(set(r["eligible"]) for r in rounds))
    def rank(k):
        gains=[r["results"][k][c]["strict"]["f1"]-r["results"]["base"][c]["strict"]["f1"]
               for r in rounds for c in ("clean","dark")]
        return (sum(gains),-int(k[0]),-float(k.split("/")[1]))
    selected=max(common,key=rank) if common else None
    a.output.write_text(json.dumps(dict(seeds=SEEDS,selected=selected,common=sorted(common)),indent=2)+"\n")


if __name__=="__main__":
    main()
