#!/usr/bin/env python3
"""Verify pinned D2 archive files and reconstruct the v1.46 numerical audit."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from ami.validation import band_profile

MANIFEST = ROOT / "validation/d2-v146-audit.json"


def git_blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def verify_sources(root, manifest):
    for name, expected in manifest["sourceFiles"].items():
        path = root / name
        actual = git_blob_id(path.read_bytes())
        if actual != expected:
            raise ValueError(f"{name}: expected blob {expected}, found {actual}")
    return len(manifest["sourceFiles"])


def measure_file(path, sample, manifest):
    fs = manifest["sampleRateHz"]
    count = round(fs * manifest["durationSeconds"])
    if path.stat().st_size != count * 8:
        raise ValueError(f"{path.name}: unexpected file size")
    values = np.fromfile(path, dtype="<f8")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: invalid waveform")
    rows = []
    for phase, (start, stop) in manifest["windowsSeconds"].items():
        window = values[round(start*fs):round(stop*fs)]
        rows.append(dict(sample=sample, phase=phase, **band_profile(
            window, fs, manifest["bandEdgesHz"])))
    return rows


def compare(actual, expected, tolerances):
    """Match row identities and report each numeric delta; fail closed."""
    def index(rows):
        result = {(r["sample"], r["phase"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("duplicate sample/phase")
        return result
    a, e = index(actual), index(expected)
    if not e or a.keys() != e.keys():
        raise ValueError("sample/phase identities differ")
    deltas = []
    for key in sorted(e):
        v, ref = a[key], e[key]
        if v["bandFractions"].keys() != ref["bandFractions"].keys():
            raise ValueError("band identities differ")
        d = {x: abs(v[x]-ref[x]) for x in ("centroidHz", "crestDb")}
        d["bandFractions"] = {b: abs(v["bandFractions"][b]-ref["bandFractions"][b])
                              for b in ref["bandFractions"]}
        passed = all(d[x] <= tolerances[x] for x in ("centroidHz", "crestDb"))
        passed &= all(x <= tolerances["bandFractions"] for x in d["bandFractions"].values())
        deltas.append({"sample": key[0], "phase": key[1], "absoluteErrors": d, "passed": passed})
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="verify archived source hashes only")
    action.add_argument("--output", type=Path, help="run into a new directory outside the checkout")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    count = verify_sources(ROOT, manifest)
    print(f"Verified {count} frozen source/result blobs at {manifest['archiveCommit']}", flush=True)
    if args.check:
        return 0
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("output must be outside the checkout")
    # Original renderer uses native Float64Array byte order.
    if sys.byteorder != "little":
        parser.error("this archived renderer requires little-endian output")
    node = shutil.which("node")
    if node is None:
        parser.error("Node.js is required; see reproduction.md")
    runtime = {"python": platform.python_version(),
               "node": subprocess.check_output([node, "--version"], text=True).strip().lstrip("v"),
               "numpy": np.__version__, "platform": platform.platform(), "architecture": platform.machine()}
    output.mkdir(parents=True, exist_ok=False)
    report = {"benchmark": manifest["id"], "archiveCommit": manifest["archiveCommit"],
              "sourceFiles": manifest["sourceFiles"],
              "manifestSha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "runtime": runtime, "runtimeMatchesTested": all(
                  runtime[k] == v for k,v in manifest["testedRuntime"].items()),
              "startedUtc": datetime.now(timezone.utc).isoformat(),
              "runs": [], "status": "incomplete"}
    start = time.monotonic()
    try:
        # Keep archived executables untouched; their output argument is external.
        actual = []
        for sample in manifest["samples"]:
            cmd = [node, str(ROOT / manifest["entrypoint"]), sample, str(output)]
            t0 = time.monotonic()
            print(f"Reconstructing {sample}...", flush=True)
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            run = {"sample": sample, "command": cmd, "seconds": time.monotonic()-t0,
                   "exitCode": result.returncode}
            report["runs"].append(run)
            (output/f"{sample}.log").write_text(result.stdout+result.stderr)
            result.check_returncode()
            raw = output/f"{sample}.f64"
            run["rawSha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
            actual.extend(measure_file(raw, sample, manifest))
        expected = json.loads((ROOT / manifest["expected"]).read_text())
        report["metrics"] = actual
        report["tolerances"] = manifest["tolerances"]
        report["deltas"] = compare(actual, expected, manifest["tolerances"])
        verify_sources(ROOT, manifest)
        report["status"] = "passed" if all(r["passed"] for r in report["deltas"]) else "failed"
    except Exception as exc:
        report["error"] = str(exc)
        report["status"] = "failed"
        raise
    finally:
        report["elapsedSeconds"] = time.monotonic()-start
        (output/"reproduction.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"{report['status']}: {output/'reproduction.json'}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
