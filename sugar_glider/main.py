"""Classifies Faraday spectra."""

import argparse
import pathlib
import sys

from astropy.io import fits
import numpy as np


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


def load_spectrum(path: pathlib.Path) -> np.recarray:
    """Loads a spectrum from a file."""
    with fits.open(path) as file:
        # Assume that the second header is a FITS table.
        # This is usually the case.
        # TODO(MatthewJA): Error here explicitly.
        data = file[1].data  # pyright: ignore[reportAttributeAccessIssue]
        if not isinstance(data, np.recarray):
            raise TypeError(
                "FITS file contains non-record array: {}".format(type(data))
            )
        expected_columns = [
            "frequency",
            "q",
            "u",
            "q_err",
            "u_err",
        ]
        for name in expected_columns:
            if name not in data.columns:
                raise ValueError(f"FITS file missing required column: {name}")

        return data.copy()


def main(argv: list[str] | None = None) -> int:
    """Classifies Faraday spectra from CLI."""
    parser = get_parser()
    if argv is not None:
        argv = argv[1:]
    args = parser.parse_args(argv)

    _ = load_spectrum(args.infiles[0])

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
