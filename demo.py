"""Run the ALOHA demo from the repository root. See python demo.py --help."""

import sys

from src.main import main

if __name__ == "__main__":
    main(["demo", *sys.argv[1:]])
