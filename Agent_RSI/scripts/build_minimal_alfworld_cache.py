#!/usr/bin/env python3
"""Create the minimal traj_data files needed by the ALFWorld task selector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    count = 0
    for split in ("train", "valid_seen"):
        split_root = args.root / "json_2.1.1" / split
        for game_file in split_root.rglob("game.tw-pddl"):
            relative = game_file.parent.relative_to(split_root)
            task_family = relative.parts[0]
            task_type = task_family.split("-", 1)[0]
            target = game_file.parent / "traj_data.json"
            target.write_text(
                json.dumps({"task_type": task_type}) + "\n", encoding="utf-8"
            )
            count += 1
    print(f"generated {count} minimal traj_data.json files", flush=True)


if __name__ == "__main__":
    main()
