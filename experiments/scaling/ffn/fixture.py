"""Prepare exact real FFN stimuli with alternating 16 KiB weight-slot addresses."""
import argparse
import json
from pathlib import Path


GATEWAYS = (12, 25)
WEIGHT_SEQUENCE_BASE = 0x4000
SLOT0 = 0x8000
SLOT_BYTES = 0x4000


def distance(source, destination):
    x0, y0 = source % 8, source // 8
    x1, y1 = destination % 8, destination // 8
    return abs(x0 - x1) + abs(y0 - y1)


def prepare(verified, new_case):
    phases = [(i, row) for i, row in enumerate(
        json.loads((verified / "phases.json").read_text())
    ) if row["step"] == 1]
    if len(phases) != 25:
        raise ValueError("Expected one full verified step with 25 phases")

    new_case.mkdir(parents=True)
    (new_case / "capture.json").symlink_to((verified / "capture.json").resolve())
    new_phases = []
    replaced = {"memory.csv", "weight_base.hex", "weight_packets.txt"}
    for phase, (prior, metadata) in enumerate(phases):
        template = verified / f"phase_{prior}"
        output = new_case / f"phase_{phase}"
        output.mkdir()
        for asset in template.iterdir():
            if asset.is_file() and asset.name not in replaced:
                (output / asset.name).symlink_to(asset.resolve())
        base = SLOT0 + (phase % 2) * SLOT_BYTES
        (output / "weight_base.hex").write_text(f"{base:04x}\n")
        original = template / "weight_packets.txt"
        with original.open() as entries, (output / "weight_packets.txt").open("w") as requests:
            for count, entry in enumerate(entries, start=1):
                code, payload = entry.split()
                header = int(code, 16)
                old_address = header >> 44 & 0xFFFF
                address = base + old_address - metadata["base"]
                assert base <= address and address + 16 <= base + SLOT_BYTES
                assert count <= 8192 and header & 15 == 5
                seq = WEIGHT_SEQUENCE_BASE + (phase % 2) * 8192 + count - 1
                dest = header >> 12 & 255
                scatter = int(distance(GATEWAYS[1], dest) < distance(GATEWAYS[0], dest))
                header &= ~((0xFFFF << 44) | (0xFFFF << 64))
                header |= address << 44 | seq << 64
                requests.write(f"{header:032x} {payload} {scatter}\n")
        assert count == metadata["writes"]
        new_phases.append(dict(metadata, base=base))
    (new_case / "phases.json").write_text(json.dumps(new_phases, indent=2) + "\n")
    schedule = [len(new_phases)] + [row["writes"] for row in new_phases]
    (new_case / "schedule.txt").write_text("\n".join(map(str, schedule)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.verified, args.out)
