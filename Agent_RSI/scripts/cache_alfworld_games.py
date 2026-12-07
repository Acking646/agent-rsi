#!/usr/bin/env python3
"""Cache ALFWorld TextWorld games with bounded parallel NFS reads."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path


def copy_game(source_file: Path, source_split: Path, target_split: Path) -> bool:
    relative = source_file.relative_to(source_split)
    target = target_split / relative
    if target.is_file() and target.stat().st_size == source_file.stat().st_size:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_file, target)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    copied = 0
    total = 0
    for split in ("train", "valid_seen"):
        source_split = args.source / "json_2.1.1" / split
        target_split = args.target / "json_2.1.1" / split
        target_split.mkdir(parents=True, exist_ok=True)
        games = list(source_split.rglob("game.tw-pddl"))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(
                partial(
                    copy_game,
                    source_split=source_split,
                    target_split=target_split,
                ),
                games,
            )
            for relative_index, did_copy in enumerate(results, start=1):
                copied += int(did_copy)
                total += 1
                if relative_index % 250 == 0:
                    print(
                        f"{split}: {relative_index}/{len(games)} files; "
                        f"new_or_updated={copied}",
                        flush=True,
                    )
        for game_file in target_split.rglob("game.tw-pddl"):
            relative = game_file.parent.relative_to(target_split)
            task_type = relative.parts[0].split("-", 1)[0]
            (game_file.parent / "traj_data.json").write_text(
                json.dumps({"task_type": task_type}) + "\n", encoding="utf-8"
            )
    logic_target = args.target / "logic"
    shutil.copytree(args.source / "logic", logic_target, dirs_exist_ok=True)
    (args.target / "json_2.1.1" / "valid_unseen").mkdir(
        parents=True, exist_ok=True
    )
    (args.target / ".complete").touch()
    print(f"cache complete: files={total}, new_or_updated={copied}", flush=True)


if __name__ == "__main__":
    main()
