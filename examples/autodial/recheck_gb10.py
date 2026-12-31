"""Recheck saved GB10 winners against their defaults, without resuming the search."""

import argparse
import json
from pathlib import Path
import runpy
import statistics


ROOT = Path(__file__).resolve().parent


def compare(operator, pairs):
    import torch

    record = json.loads((ROOT / "results" / f"{operator}.json").read_text())
    if record["status"] != "finished" or record["hardware"]["gpu"] != torch.cuda.get_device_name():
        raise ValueError(f"Need a finished search on this GPU for {operator}")
    wrapper = runpy.run_path(str(ROOT / f"auto_{operator}.py"))
    if wrapper["saved_config"]() != record["best"]["config"]:
        raise ValueError(f"Saved configuration does not match {operator}")
    benchmark = wrapper["main"]
    samples = {"default": [], "saved": []}
    for index in range(pairs):
        order = ("default", "saved") if index % 2 == 0 else ("saved", "default")
        for name in order:
            torch.manual_seed(index)
            config = record["baseline"]["config"] if name == "default" else None
            samples[name].append(float(benchmark(dials=config)))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {
        "operator": operator,
        "experiment": record["best"]["experiment"],
        "runs_ms": samples,
        "median_ms": medians,
        "speedup": medians["default"] / medians["saved"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator")
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    print(json.dumps(compare(args.operator, args.pairs)))
