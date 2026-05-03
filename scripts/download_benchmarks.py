#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from covar.resources import DEFAULT_DATASETS, download_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Download benchmark datasets referenced by idea.md.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Datasets to download. Default: truthfulqa halueval factchd halueval_wild",
    )
    parser.add_argument("--force", action="store_true", help="Redownload files even if they already exist.")
    args = parser.parse_args()

    report = download_datasets(args.output_dir, dataset_names=args.datasets, force=args.force)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
