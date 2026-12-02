"""Split preverified private PCM views across images that fit the factory slot."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clock_target"))
from sealed_replay_cases import DISPOSITIONS, demand, sha256, write_fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sealed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("put the private output directory outside the firmware worktree")
    os.umask(0o077)
    fixtures = args.sealed
    cases = json.loads((fixtures / "cases.local.json").read_text())
    pins = json.loads((fixtures / "pcm.local.json").read_text())
    source = (fixtures / "ClockTargetCases.h").read_text()
    arrays = re.findall(r"^inline constexpr int16_t Audio(\d+)\[\] = \{\n([\d,\s-]+)\n\};$", source, re.M)
    ids = [row["id"] for row in cases]
    demand(len(cases) == len(arrays) == len(set(ids)) == len(pins) == 30, "unexpected sealed suite")
    demand(sum(case.startswith("hist-") for case in ids) == 20, "historical views missing")
    demand(all(re.fullmatch(r"(?:hist|diag|full)-\d\d-(?:raw|retained)", case) for case in ids),
           "unexpected sealed identifier")
    payloads = []
    for index, (row, (number, values)) in enumerate(zip(cases, arrays)):
        pcm = b"".join(struct.pack("<h", int(n)) for n in values.replace(",", " ").split())
        demand(int(number) == index and 0 < len(pcm) <= 128000
               and sha256(pcm).hexdigest() == pins[row["id"]], "sealed PCM differs")
        demand(0 <= row["upstream"] < len(DISPOSITIONS), "sealed disposition differs")
        expected = f'{{"{row["id"]}", Audio{index}, {row["intent"]}, TurnDisposition::{DISPOSITIONS[row["upstream"]][1]}}},'
        demand(expected in source, "sealed labels differ")
        payloads.append((row, pcm))

    model = dict((name.lower(), value) for name, value in
                 re.findall(r'ClockTarget(Means|Variances)Sha\[\] = "([0-9a-f]{64})";', source))
    demand(set(model) == {"means", "variances"}, "sealed acoustic model markers missing")
    args.output.mkdir(mode=0o700)
    # Keep neighboring raw/retained cases together and balance flash bytes.
    panels = [[], []]
    totals = [0, 0]
    for start in range(0, len(payloads), 2):
        pair = payloads[start:start + 2]
        names = [row["id"].rsplit("-", 1)[0] for row, _ in pair]
        demand(names[0] == names[1] and [row["id"].rsplit("-", 1)[1] for row, _ in pair]
               == ["raw", "retained"], "raw/retained pair differs")
        position = totals.index(min(totals))
        panels[position].extend(pair)
        totals[position] += sum(len(pcm) for _, pcm in pair)
    for i, panel in enumerate(panels, 1):
        write_fixtures(args.output / f"panel-{i}", panel, model)
    print(f"BB_APP_PANELS {len(panels[0])} {len(panels[1])} {sum(totals)}")


if __name__ == "__main__":
    main()
