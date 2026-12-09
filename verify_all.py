"""Quick XML and JSON integrity verification for Phase-0 and Phase-1 artifacts."""

from __future__ import annotations

import glob
import json
import os
import xml.etree.ElementTree as ET


def main() -> None:
    base = "/Users/rahim/Downloads/control-leverage-probe"
    for svg in sorted(glob.glob(os.path.join(base, "figures", "*.svg"))):
        root = ET.parse(svg).getroot()
        print(f"OK SVG: {os.path.basename(svg)} ({root.attrib['width']}x{root.attrib['height']}, {len(list(root))} elems)")
    for jp in [
        os.path.join(base, "out", "summary.json"),
        os.path.join(base, "out_phase1", "phase1_summary.json"),
        os.path.join(base, "out_phase1", "fair_copy_summary.json"),
    ]:
        if os.path.exists(jp):
            with open(jp) as f:
                data = json.load(f)
            print(f"OK JSON: {os.path.relpath(jp, base)} (keys={list(data.keys())})")


if __name__ == "__main__":
    main()
