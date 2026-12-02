"""Run a local ESP32-S3 replay image in QEMU and compare its UART decisions."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import re
import selectors
import subprocess
import time


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run_image(qemu, image, output, timeout, *, efuse_data=bytes(1024), stop=None):
    efuse = output / "efuse.bin"
    with efuse.open("xb") as file:
        file.write(efuse_data)
    command = [
        str(qemu), "-nographic", "-nic", "none", "-snapshot", "-M", "esp32s3", "-m", "8M",
        "-global", "driver=ssi_psram,property=is_octal,value=true",
        "-global", "driver=esp32s3.gpio,property=strap_mode,value=0x04",
        "-drive", f"file={efuse},if=none,format=raw,id=efuse",
        "-global", "driver=nvram.esp32s3.efuse,property=drive,value=efuse",
        "-drive", f"file={image},if=mtd,format=raw",
    ]
    log = output / "qemu.log"
    if stop is None:
        stop = re.compile(rb"^BB_CLOCK_(?:PASS|FAIL|MODEL_MISMATCH)\r?\n", re.M)
    with log.open("xb", buffering=0) as dest, selectors.DefaultSelector() as ready:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        try:
            ready.register(process.stdout, selectors.EVENT_READ)
            tail = b""
            while time.monotonic() < deadline:
                if not ready.select(timeout=1):
                    continue
                chunk = os.read(process.stdout.fileno(), 8192)
                if not chunk:
                    break
                dest.write(chunk)
                if stop.search(tail + chunk):
                    break
                tail = (tail + chunk)[-64:]
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    return log


def summarize(log, expected):
    content = log.read_text(errors="replace")
    rows = []
    for name, intent, disposition, elapsed, passed in re.findall(
        r"^BB_CLOCK_CASE (\S+) (\d+) (\d+) (\d+) ([01])$", content, re.M
    ):
        rows.append(dict(id=name, intent=int(intent), upstream=int(disposition),
                         elapsed_us=int(elapsed), passed=passed == "1"))
    heap_rows = [
        dict(id=name, internal_min=int(internal), psram_min=int(psram))
        for name, internal, psram in re.findall(r"^BB_PILOT_CASE_HEAP (\S+) (\d+) (\d+)$", content, re.M)
    ]
    matches = len(rows) == len(expected) and all(
        all(row[key] == reference[key] for key in ("id", "intent", "upstream"))
        for row, reference in zip(rows, expected)
    )

    def metrics(marker):
        match = re.search(r"^" + marker + r" ([0-9 ]+)$", content, re.M)
        return list(map(int, match[1].split())) if match else []

    limit = metrics("BB_PILOT_INFERENCE_WINDOW_US")
    timings = [row["elapsed_us"] for row in rows]
    return dict(cases=rows, case_heap=heap_rows, cases_match=matches,
                firmware_decisions_ok=bool(rows) and all(row["passed"] for row in rows),
                budget_us=limit[0] if limit else None,
                within_budget=sum(t <= limit[0] for t in timings) if limit else None,
                median_us=median(timings) if timings else None,
                max_us=max(timings, default=None),
                model_ready="BB_CLOCK_MODEL_OK\n" in content,
                d6_ready=metrics("BB_D6_INSTALLED") == [1], pool_ready="BB_BUTTER_POOL active=1\n" in content,
                warmup_us=metrics("BB_CLOCK_WARMUP"), starting_heap=metrics("BB_CLOCK_HEAP_BEFORE"),
                final_and_minimum_heap=metrics("BB_CLOCK_HEAP_AFTER"), stack_free=metrics("BB_CLOCK_STACK_FREE"),
                passed="BB_CLOCK_PASS\n" in content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("qemu", "image", "cases", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--full-profile", action="store_true",
                        help="also require the joint D6/Butter searches, per-case heap and inference budget")
    args = parser.parse_args()
    if args.image.stat().st_size != 4 * 1024 * 1024:
        parser.error("expected a local 4 MiB emulator image")
    expected = json.loads(args.cases.read_text())
    if not expected:
        parser.error("expected a nonempty case list")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("put the run directory outside the firmware worktree")
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    before = digest(args.image)
    log = run_image(args.qemu.resolve(), args.image.resolve(), args.output.resolve(), args.timeout)
    result = summarize(log, expected)
    result.update(image_sha256=before, image_unchanged=before == digest(args.image),
                  cases_sha256=digest(args.cases), log_sha256=digest(log))
    profile_ok = (not args.full_profile or
                  (result["d6_ready"] and result["pool_ready"] and
                   [row["id"] for row in result["case_heap"]] == [row["id"] for row in expected] and
                   result["within_budget"] == len(expected)))
    result["full_profile_requested"] = args.full_profile
    result["profile_ok"] = profile_ok
    result["qemu_sha256"] = digest(args.qemu)
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("cases", "case_heap")}))
    required = ("cases_match", "firmware_decisions_ok", "model_ready", "passed", "image_unchanged", "profile_ok")
    return 0 if all(result[k] for k in required) else 1


if __name__ == "__main__":
    raise SystemExit(main())
