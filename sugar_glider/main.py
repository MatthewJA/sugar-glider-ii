"""Classifies Faraday spectra."""

import argparse
import pathlib
import sys


def get_parser() -> argparse.ArgumentParser:
    """Builds an ArgumentParser."""
    parser = argparse.ArgumentParser(
        prog="sgii",
        description="Quick, interpretable Faraday complexities",
        epilog="If you use this work, please cite: Alger et al. (2021; doi:10.1017/pasa.2021.10).",
    )
    parser.add_argument(
        "infiles", nargs="+", type=pathlib.Path, help="FITS spectra tables"
    )

    return parser


def main(argv: list[str] | None) -> int:
    """Classifies Faraday spectra from CLI."""
    parser = get_parser()
    _ = parser.parse_args(argv[1:] if argv else None)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
