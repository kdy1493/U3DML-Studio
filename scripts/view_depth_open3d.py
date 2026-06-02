from __future__ import annotations

import sys

from universal_open3d_ml.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["view", *sys.argv[1:]]))
