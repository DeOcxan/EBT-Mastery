"""Fetch and check text8 into data/text8 (method.md section 21.1).

    python -m tools.download_text8

Run from the repository root; it stops before it writes anything if the working directory is
not the root. The checks are those of `equipoise.tasks.text8.download`: the size and SHA-256 of
the zip, and the length, the 27 symbols, the absence of two consecutive spaces and the SHA-256
of the extracted file.
"""

import argparse
from pathlib import Path

from equipoise.experiments.cli import require_repository_root
from equipoise.tasks.text8 import download

DIRECTORY = Path("data/text8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    require_repository_root()
    print(download(DIRECTORY))


if __name__ == "__main__":
    main()
