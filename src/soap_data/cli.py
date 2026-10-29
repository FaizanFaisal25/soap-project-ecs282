from __future__ import annotations

import argparse
import json
from pathlib import Path

from .acquire import acquire
from .build import build


def main() -> None:
    parser = argparse.ArgumentParser(prog="soap-data", description="Acquire and preprocess the SOAP study datasets")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("acquire", "build", "all"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--project-root", type=Path, default=Path.cwd())
        sub.add_argument("--raw-root", type=Path)
        sub.add_argument("--output-root", type=Path)
        sub.add_argument("--config", type=Path)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    raw_root = (args.raw_root or project_root / "data/raw").resolve()
    if args.command in {"acquire", "all"}:
        print(json.dumps(acquire(raw_root), indent=2))
    if args.command in {"build", "all"}:
        print(json.dumps(build(project_root, raw_root=raw_root, output_root=args.output_root, config_path=args.config), indent=2))


if __name__ == "__main__":
    main()
