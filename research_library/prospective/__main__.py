"""List, inspect or recompile the offline P4, P5 and P6 candidate circuits."""

import argparse
import json

from . import MANIFEST_SHA256, catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--program", choices=("P4", "P5", "P6"))
    select.add_argument("--case", help="exact ID, e.g. P4_a20_X")
    parser.add_argument("--verify", action="store_true", help="also recompile the entire catalog")
    args = parser.parse_args()
    try:
        index = catalog(verify=args.verify)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    rows = [
        row
        for row in index["cases"]
        if (args.program is None or row["program"] == args.program)
        and (args.case is None or row["id"] == args.case)
    ]
    if not rows:
        parser.error("unknown case")
    print(
        json.dumps(
            {
                "manifest_sha256": MANIFEST_SHA256,
                "execution_class": index["execution_class"],
                "hardware": index["hardware"],
                "hashes_checked": len(index["cases"]),
                "recompiled": len(index["cases"]) if args.verify else 0,
                "cases": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
