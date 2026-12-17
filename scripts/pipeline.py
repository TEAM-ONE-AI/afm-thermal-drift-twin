"""Run the whole study, step by step, as listed in config/config.toml under [pipeline].

    uv run python -m scripts.pipeline                 # every step with run = true, in order
    uv run python -m scripts.pipeline --list          # the steps, what each makes, and whether it runs
    uv run python -m scripts.pipeline --only study exam video-numbers
    uv run python -m scripts.pipeline --skip exam     # everything else
    uv run python -m scripts.pipeline --quick         # only the steps of a few minutes: a check that everything works

Each step is one command. Each run writes reports/pipeline_record.json: version, git commit, machine, the steps run,
how long each took, and sha256 checksums of the inputs (code, config, lock files) and of every file the steps made.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime

from thermal_drift_twin.paths import CONFIG, CONFIG_FILE, RESULTS, ROOT

HERE = ROOT
QUICK_MINUTES = 2  # --quick runs only steps expected to take at most this long


def steps():
    pipeline = CONFIG["pipeline"]
    return {name: pipeline["steps"][name] for name in pipeline["order"]}


def chosen(args):
    all_steps = steps()
    unknown = set(args.only or []) | set(args.skip or [])
    unknown -= set(all_steps)
    if unknown:
        sys.exit(f"unknown steps: {sorted(unknown)}; known: {list(all_steps)}")
    if args.only:
        return [name for name in all_steps if name in args.only]
    picked = [name for name, step in all_steps.items() if step["run"] and name not in (args.skip or [])]
    if args.quick:
        picked = [name for name in picked if all_steps[name]["minutes"] <= QUICK_MINUTES]
    return picked


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True).stdout
        return out.stdout.strip() + (" (with uncommitted changes)" if dirty.strip() else "")
    except OSError, subprocess.CalledProcessError:
        return "not a git repository"


def inputs():
    files = [CONFIG_FILE, ROOT / "uv.lock", ROOT / "pyproject.toml", *sorted((ROOT / "scripts").glob("*.py"))]
    files += sorted((ROOT / "src" / "thermal_drift_twin").glob("*.py"))
    return {str(f.relative_to(HERE)): sha256(f) for f in files if f.exists()}


def run_step(name, step):
    command = [sys.executable if part == "{python}" else part for part in step["command"]]
    print(f"\n=== {name}: {step['about']} (about {step['minutes']} min)\n    {' '.join(step['command'])}", flush=True)
    started = time.time()
    subprocess.run(command, cwd=HERE, check=True)
    made = {m: sha256(HERE / m) for m in step["makes"] if (HERE / m).exists()}
    missing = [m for m in step["makes"] if m not in made]
    if missing:
        raise RuntimeError(f"step {name} did not make {missing}")
    return {"seconds": round(time.time() - started, 1), "made": made}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="STEP")
    parser.add_argument("--skip", nargs="+", metavar="STEP")
    parser.add_argument("--quick", action="store_true", help=f"only steps of at most {QUICK_MINUTES} min")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for name, step in steps().items():
            print(f"{'on ' if step['run'] else 'off'}  {name:16} ~{step['minutes']:>4} min  {step['about']}")
            for made in step["makes"]:
                print(f"{'':27}-> {made}")
        return
    record = {
        "version": CONFIG["run"]["version"],
        "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "inputs_sha256": inputs(),
        "steps": {},
    }
    for name in chosen(args):
        record["steps"][name] = run_step(name, steps()[name])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "pipeline_record.json").write_text(json.dumps(record, indent=1))
    print(f"\nDone: {', '.join(record['steps']) or 'no steps'}. Record: reports/pipeline_record.json")


if __name__ == "__main__":
    main()
