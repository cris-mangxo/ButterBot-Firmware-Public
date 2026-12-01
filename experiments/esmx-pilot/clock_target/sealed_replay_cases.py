"""Export desktop-verified, sealed PCM episodes to a private ESP32-S3 replay directory."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import wave


DISPOSITIONS = (
    ("accepted", "Accepted"), ("no_match", "NoMatch"), ("invalid_audio", "InvalidAudio"),
    ("fact_veto", "FactVeto"), ("unconfirmed_dice", "UnconfirmedDice"), ("phrase_rejected", "PhraseRejected"),
    ("dice_negation_veto", "DiceNegationVeto"), ("dice_negation_conflict", "DiceNegationConflict"),
    ("dice_follow_up", "DiceFollowUp"),
)


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def invoke(program, flags, data, env):
    return subprocess.run([program, *flags], input=data, env=env, capture_output=True, check=True,
                          timeout=40).stdout


def keeps_retraction(pcm, retained, begin, end):
    # Match the longest contiguous part of the retained PCM with the source.
    # Capture may append digital silence outside the source.
    samples = memoryview(retained).cast("h")
    first = next((i for i, sample in enumerate(samples) if sample), None)
    if first is None or not 0 <= begin < end <= len(pcm) // 2:
        return False
    tail = next(i for i, sample in enumerate(reversed(samples)) if sample)
    anchor = retained[2 * first:2 * (len(samples) - tail)]
    aligned = None
    at = pcm.find(anchor)
    while at >= 0:
        offset = at - 2 * first
        if offset >= 0 and offset % 2 == 0:
            overlap = min(len(retained), len(pcm) - offset)
            if pcm[offset:offset + overlap] == retained[:overlap]:
                if aligned is not None:
                    return False
                aligned = offset // 2
        at = pcm.find(anchor, at + 1)
    return aligned is not None and aligned <= begin and end <= aligned + len(samples)


def case_views(prefix, directory, args, programs, model, env):
    demand(re.fullmatch("[a-z][a-z0-9-]*", prefix), "invalid case prefix")
    manifest = directory / "panel.local.json"
    spec = json.loads(manifest.read_text())
    receipt = json.loads((directory / "receipt.local.json").read_text())
    demand(receipt["manifest_sha256"] == digest(manifest) and
           spec["source_sha"] == receipt["source_sha_declared"] == args.host_source_sha and
           spec["artifact_sha256"] == receipt["artifact_sha256"] and
           all(spec["artifact_sha256"][name] == expected for name, expected in programs.items()) and
           spec["clock_files_sha256"] == model and receipt["label_injected"] is False,
           "panel inputs do not match the verified desktop receipt")
    for i, (row, verified) in enumerate(zip(spec["episodes"], receipt["episodes"], strict=True), 1):
        name = Path(row["wav"])
        demand(name.name == row["wav"] and name.suffix == ".wav", "invalid local WAV name")
        wav = directory / name
        demand(not wav.is_symlink() and digest(wav) == row["wav_sha256"], "WAV pin mismatch")
        with wave.open(str(wav)) as audio:
            demand((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2) and
                   4160 <= audio.getnframes() <= 64000, "PCM outside the replay format or budget")
            pcm = audio.readframes(audio.getnframes())
        retained = invoke(args.capture, ("--pcm-with-hangover",), pcm, env)
        for view, data in (("raw", pcm), ("retained", retained)):
            expected = verified[view]
            label = row["expected"]
            demand(type(label) is int and label in (0, 1, 3, 5, 6) and expected["status"] == "verified" and
                   expected["observed"] == label and len(data) == expected["samples"] * 2 and
                   8320 <= len(data) <= 128000, "case view lacks matching desktop evidence")
            if view == "retained" and "required_retained_samples" in row:
                demand(expected["required_retained_interval"] == "verified" and
                       keeps_retraction(pcm, data, *row["required_retained_samples"]), "retraction was not retained")
            demand(int(invoke(args.recognizer, (), data, env)) == label, "desktop recognition changed")
            upstream = json.loads(invoke(args.recognizer, ("--decision",), data, env))
            names = [value for value, _ in DISPOSITIONS]
            if label == 0:
                demand(upstream["intent"] == 0 and upstream["disposition"] == expected["disposition"],
                       "abstention disposition changed")
            yield dict(id=f"{prefix}-{i:02}-{view}", intent=label, upstream=names.index(upstream["disposition"])), data


def write_fixtures(output, cases, model):
    output.mkdir(mode=0o700)
    with (output / "ClockTargetCases.h").open("x") as file:
        file.write('#pragma once\n#include "Audio/EsMxPilot/Recognition.h"\n#include <span>\nnamespace EsMx::Pilot {\n')
        for i, (_, pcm) in enumerate(cases):
            values = struct.unpack(f"<{len(pcm) // 2}h", pcm)
            file.write(f"inline constexpr int16_t Audio{i}[] = {{\n")
            for offset in range(0, len(values), 26):
                file.write("    " + ", ".join(map(str, values[offset:offset + 26])) + ",\n")
            file.write("};\n")
        file.write("struct TargetCase {const char* name; std::span<const int16_t> samples;"
                   " unsigned intent; TurnDisposition upstream;};\n"
                   "inline constexpr TargetCase TargetCases[]{\n")
        for i, (row, _) in enumerate(cases):
            disposition = DISPOSITIONS[row["upstream"]][1]
            file.write(f'{{"{row["id"]}", Audio{i}, {row["intent"]}, TurnDisposition::{disposition}}},\n')
        file.write("};\n}\n")
        for name in ("Means", "Variances"):
            file.write(f'inline constexpr char ClockTarget{name}Sha[] = "{model[name.lower()]}";\n')
    (output / "cases.local.json").write_text(json.dumps([row for row, _ in cases], indent=2) + "\n")
    pins = {row["id"]: sha256(pcm).hexdigest() for row, pcm in cases}
    (output / "pcm.local.json").write_text(json.dumps(pins, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recognizer", "capture", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host-source-sha", required=True)
    parser.add_argument("--panel", nargs=2, action="append", metavar=("PREFIX", "DIRECTORY"), required=True)
    args = parser.parse_args()
    demand(re.fullmatch("[0-9a-f]{40}", args.host_source_sha), "invalid source SHA")
    demand(len(args.panel) == len({prefix for prefix, _ in args.panel}), "duplicate panel prefixes")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("put the fixture directory outside the firmware worktree")
    args.model = args.model.resolve()
    args.recognizer = args.recognizer.resolve()
    args.capture = args.capture.resolve()
    os.umask(0o077)
    model = {item.name: digest(item) for item in args.model.iterdir()}
    programs = {name: digest(getattr(args, name)) for name in ("recognizer", "capture")}
    env = {"PATH": os.defpath, "LC_ALL": "C", "BB_ESMX_CLOCK_ACOUSTIC_DIR": str(args.model)}
    cases = [case for prefix, folder in args.panel
             for case in case_views(prefix, Path(folder), args, programs, model, env)]
    demand(cases, "empty replay panel")
    write_fixtures(args.output, cases, model)
    print(f"Generated {len(cases)} replay views")


if __name__ == "__main__":
    main()
