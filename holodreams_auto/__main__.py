"""命令行入口（``python -m holodreams_auto``）。"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
