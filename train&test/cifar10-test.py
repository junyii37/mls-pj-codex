"""Legacy entry point. Prefer python -m mynn.cli test cifar10."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mynn.cli import main

    main(["test", "cifar10", *sys.argv[1:]])
