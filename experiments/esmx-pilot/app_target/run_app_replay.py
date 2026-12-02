"""Measure both panels of the full robot app replay in ESP32-S3 QEMU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clock_target"))
from run_replay import digest, run_image

TERMINAL = re.compile(rb"^(?:BB_APP_(?:DECISIONS_OK|FAIL|NO_[A-Z]+|WRONG_EFUSE)\r?\n|Rebooting\.\.\.\r?\n)", re.M)
CASE = re.compile(r"^BB_APP_CASE (\S+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) ([01]) ([01])$", re.M)
ACTIVE = re.compile(r"^BB_APP_ACTIVE (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$", re.M)


def virtual_efuse():
    # Espressif QEMU packs blocks 0 and 1 at 24 bytes each, then 32 bytes each.
    data = bytearray(1024)
    data[48 + 128 // 8] = 1   # BLK2 major=1, skip unsupported ADC self-calibration.
    data[80:84] = bytes.fromhex("51420500")  # BLK3 marker and vendor Butter Bot PID.
    return bytes(data)


def run_panel(qemu, image, manifest, output, timeout):
    expected = json.loads(manifest.read_text())
    image_hash = digest(image)
    log = run_image(qemu, image, output, timeout, efuse_data=virtual_efuse(), stop=TERMINAL)
    content = log.read_text(errors="replace")
    found = []
    for label, intent, upstream, time, worker, psram, frames, passed, budget in CASE.findall(content):
        found.append(dict(id=label, intent=int(intent), upstream=int(upstream), elapsed_us=int(time), worker_us=int(worker),
                          psram_min=int(psram), afe_frames=int(frames), passed=passed == "1",
                          under_3s=budget == "1"))
    active = ACTIVE.findall(content)
    keys = ("initial_frames", "psram_before_warmup", "psram_warm", "psram_listening", "aac_pcm_bytes", "ir_entries")
    services = dict(zip(keys, map(int, active[0]))) if len(active) == 1 else {}
    projected = [{key: row[key] for key in ("id", "intent", "upstream")} for row in found]
    assert_valid = all(row["passed"] and row["afe_frames"] > 0 and row["psram_min"] > 0
                       and 0 < row["elapsed_us"] <= row["worker_us"]
                       and row["under_3s"] == (row["worker_us"] < 3_000_000)
                       for row in found)
    passed = (bool(services.get("initial_frames")) and bool(services.get("aac_pcm_bytes"))
              and projected == expected and assert_valid and content.count("BB_APP_DECISIONS_OK\n") == 1
              and not re.search(r"Guru Meditation|Stack canary|Task watchdog got triggered|abort\(\)", content)
              and digest(image) == image_hash)
    return {"passed": passed, "cases": found, "services": services}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", nargs=2, type=Path, metavar=("IMAGE", "CASES"), action="append", required=True)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("put the private output directory outside the firmware worktree")
    if len(args.panel) != 2 or any(image.stat().st_size != 16 * 1024 * 1024 for image, _ in args.panel):
        parser.error("expected two local 16 MiB QEMU images")

    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    results = []
    for i, (image, expected) in enumerate(args.panel, 1):
        output = args.output / f"panel-{i}"
        output.mkdir(mode=0o700)
        results.append(run_panel(args.qemu, image, expected, output, args.timeout))

    rows = [row for panel in results for row in panel["cases"]]
    ids = {row["id"] for row in rows}
    passed = all(panel["passed"] for panel in results) and len(rows) == len(ids) == 30
    latencies = [row["elapsed_us"] for row in rows]
    summary = dict(
        passed=passed,
        total=len(rows),
        historical=sum(label.startswith("hist-") for label in ids),
        intent_counts=dict(Counter(row["intent"] for row in rows)),
        disposition_counts=dict(Counter(row["upstream"] for row in rows)),
        views_under_3s=sum(row["under_3s"] for row in rows),
        max_us=max(latencies, default=None),
        worker_max_us=max((row["worker_us"] for row in rows), default=None),
        median_us=median(latencies) if latencies else None,
        psram_min=min((row["psram_min"] for row in rows), default=None),
        afe_frames_min=min((row["afe_frames"] for row in rows), default=None),
        services=[panel["services"] for panel in results],
    )
    for intent, label in ((1, "butter"), (6, "d6")):
        summary[f"{label}_max_us"] = max((row["elapsed_us"] for row in rows if row["intent"] == intent), default=None)
    (args.output / "cases.local.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0 if passed and summary["historical"] == 20 and summary["views_under_3s"] == 30 else 1


if __name__ == "__main__":
    raise SystemExit(main())
