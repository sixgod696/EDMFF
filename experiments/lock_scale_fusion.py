import argparse,json
from pathlib import Path
from .scale_fusion_audit import gate


def convert(raw):
    base=raw["models"]["base"]
    out={"baseline":{"threshold":base["threshold"]}}
    for k,v in raw["models"].items():
        if k!="base" and v["locked"] is not None:
            t=v["locked"]
            if not gate(v["grid"][t],base["results"]):raise ValueError("candidate did not pass the saved development gate")
            out[k]=dict(locked=t,grid={t:{"passes":True}})
    return dict(seed=raw["seed"],dev=raw["dev"],models=out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(convert(json.loads(a.source.read_text())),indent=2)+"\n")
