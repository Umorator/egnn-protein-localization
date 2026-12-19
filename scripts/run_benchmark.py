"""Full EGNN benchmark: ablations A-D x graph variants x seeds, plus
architecture variants (pooling, depth, hidden dim, coordinate updates).

Resumable: configurations whose metrics JSON already exists are skipped.

Usage: python scripts/run_benchmark.py [--config configs/default.yaml]
"""

import argparse
import itertools
import json
import logging
import subprocess
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("benchmark")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    seeds = cfg["training"]["seeds"]
    variants = [v["name"] for v in cfg["graphs"]["variants"]]
    out = Path(cfg["results_dir"]) / "egnn"

    jobs = []
    # ablations on the default graph (radius8)
    for ab, seed in itertools.product("ABCD", seeds):
        jobs.append(dict(variant="radius8", ablation=ab, seed=seed,
                         run_name=f"egnn_radius8_{ab}_s{seed}"))
    # graph variants on the full model (ablation C)
    for v, seed in itertools.product(variants, seeds):
        jobs.append(dict(variant=v, ablation="C", seed=seed,
                         run_name=f"egnn_{v}_C_s{seed}"))
    # no-geometry counterparts under attention pooling (isolates the
    # geometry effect at the best pooling setting)
    for ab, seed in itertools.product("AB", seeds):
        jobs.append(dict(variant="radius8", ablation=ab, seed=seed, pooling="attention",
                         run_name=f"egnn_radius8_{ab}_pool-attention_s{seed}"))
    # architecture variants (radius8, ablation C)
    arch_seeds = seeds[:1]
    for pooling, seed in itertools.product(["max", "attention"], seeds):  # all seeds: key finding
        jobs.append(dict(variant="radius8", ablation="C", seed=seed, pooling=pooling,
                         run_name=f"egnn_radius8_C_pool-{pooling}_s{seed}"))
    for nl, seed in itertools.product([2, 6], arch_seeds):
        jobs.append(dict(variant="radius8", ablation="C", seed=seed, n_layers=nl,
                         run_name=f"egnn_radius8_C_layers{nl}_s{seed}"))
    for hd, seed in itertools.product([64, 256], arch_seeds):
        jobs.append(dict(variant="radius8", ablation="C", seed=seed, hidden_dim=hd,
                         run_name=f"egnn_radius8_C_hidden{hd}_s{seed}"))
    for seed in arch_seeds:
        jobs.append(dict(variant="radius8", ablation="C", seed=seed, update_coords=True,
                         run_name=f"egnn_radius8_C_coords_s{seed}"))

    done, skipped = 0, 0
    for j in jobs:
        if (out / f"{j['run_name']}_metrics.json").exists():
            skipped += 1
            continue
        cmd = [sys.executable, "scripts/train_egnn.py", "--config", args.config,
               "--variant", j["variant"], "--ablation", j["ablation"],
               "--seed", str(j["seed"]), "--run-name", j["run_name"]]
        for flag, key in [("--pooling", "pooling"), ("--n-layers", "n_layers"),
                          ("--hidden-dim", "hidden_dim")]:
            if key in j:
                cmd += [flag, str(j[key])]
        if j.get("update_coords"):
            cmd.append("--update-coords")
        if args.epochs:
            cmd += ["--epochs", str(args.epochs)]
        log.info("running %s", j["run_name"])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            log.error("%s FAILED:\n%s", j["run_name"], r.stderr[-2000:])
        else:
            done += 1
    log.info("benchmark done: %d ran, %d skipped (cached)", done, skipped)


if __name__ == "__main__":
    main()
