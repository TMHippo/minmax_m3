from __future__ import annotations

import sys


def main() -> int:
    try:
        from m3_pipeline.cli import main as cli_main
    except ImportError:
        print("The mm3 CLI arrives in Sprint 6 (Task 16); it is not implemented yet.", file=sys.stderr)
        return 2
    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
