#!/usr/bin/env python
"""Submit (or print) the SLURM jobs of an experiment matrix (configs/matrix/*.yaml)."""

from __future__ import annotations

import argparse
import itertools
import json
import re
import shlex
import subprocess
from pathlib import Path

import yaml


def fmt_override(k, v) -> str:
    if isinstance(v, (dict, list)):
        return f"{k}={json.dumps(v)}"
    if isinstance(v, bool):
        return f"{k}={'true' if v else 'false'}"
    return f"{k}={v}"


def expand(exp: dict, defaults: dict):
    grid = exp.get("grid", {})
    keys = list(grid)
    for values in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
        g = dict(zip(keys, values))
        name = exp["name"].format(**g)
        sb = {**defaults.get("sbatch", {}), **exp.get("sbatch", {})}
        script = exp.get("script", defaults.get("script"))
        if "command" in exp:
            yield name, script, sb, None, None, [str(c) for c in exp["command"]]
            continue
        ov = dict(exp.get("overrides", {}))
        for k, v in g.items():
            ov[k] = v
        if "per_model" in exp and g.get("model") in exp["per_model"]:
            ov.update(exp["per_model"][g["model"]])
        ov["name"] = name
        yield name, script, sb, exp["config"], f"runs/{name}", [fmt_override(k, v) for k, v in ov.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("--only", default=None, help="regex on experiment names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--partition", default=None)
    ap.add_argument("--account", default=None)
    a = ap.parse_args()
    m = yaml.safe_load(Path(a.matrix).read_text())
    defaults = m.get("defaults", {})
    Path("logs").mkdir(exist_ok=True)
    for exp in m["experiments"]:
        for name, script, sb, config, run_dir, args in expand(exp, defaults):
            if a.only and not re.search(a.only, name):
                continue
            cmd = ["sbatch", f"--job-name={name}"]
            for k, v in sb.items():
                if v is None or v == "":  # e.g. `gres: null` drops the default GPU for CPU jobs
                    continue
                cmd.append(f"--{k}={v}")
            if a.partition:
                cmd.append(f"--partition={a.partition}")
            if a.account:
                cmd.append(f"--account={a.account}")
            cmd.append(script)
            if config:
                cmd += [config, run_dir] + args
            else:
                cmd += args
            print(" ".join(shlex.quote(c) for c in cmd))
            if not a.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
