#!/usr/bin/env python3
"""Copy a sharded local model to a RAM-backed directory in parallel."""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def copy_one(source: Path, target_root: Path) -> tuple[str, int, bool]:
    target = target_root / source.name
    if target.is_file() and target.stat().st_size == source.stat().st_size:
        return source.name, source.stat().st_size, False
    temporary = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    shutil.copystat(source, target)
    return source.name, source.stat().st_size, True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    files = [path for path in args.source.iterdir() if path.is_file()]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(copy_one, source, args.target): source for source in files
        }
        for future in as_completed(futures):
            name, size, copied = future.result()
            print(
                f"{'copied' if copied else 'cached'} {name} ({size / 2**30:.2f} GiB)",
                flush=True,
            )
    for source in files:
        target = args.target / source.name
        if not target.is_file() or target.stat().st_size != source.stat().st_size:
            raise RuntimeError(f"cache verification failed: {source.name}")
    (args.target / ".complete").touch()
    print(f"model cache complete: {args.target}", flush=True)


if __name__ == "__main__":
    main()
