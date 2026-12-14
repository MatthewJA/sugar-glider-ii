"""Classifies Faraday spectra."""

import argparse
import pathlib
import sys
import tomllib

from astropy.io import fits
import numpy as np


def get_parser() -> argparse.ArgumentParser:
    """Builds an ArgumentParser."""
    parser = argparse.ArgumentParser(
        prog="sgii",
        description="Quick, interpretable Faraday complexities",
        epilog="If you use this work, please cite: Alger et al. (2021; doi:10.1017/pasa.2021.10).",
    )
    subparsers = parser.add_subparsers(dest="command")

    parser_classify = subparsers.add_parser(
        "classify", help="Classify polarisation spectra"
    )
    parser_classify.add_argument(
        "infiles", nargs="+", type=pathlib.Path, help="FITS spectra tables"
    )

    parser_train = subparsers.add_parser("train", help="Train a new classifier")
    parser_train.add_argument(
        "config",
        help="TOML file specifying the classifier parameters",
        type=pathlib.Path,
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


def train(config_path: pathlib.Path) -> int:
    """Trains a new classifier."""
    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    print(config)

    return 0


def main(argv: list[str] | None = None) -> int:
    """Trains a new classifier or classifies Faraday spectra."""
    parser = get_parser()
    if argv is not None:
        argv = argv[1:]
    args = parser.parse_args(argv)

    match args.command:
        case "classify":
            _ = load_spectrum(args.infiles[0])
        case "train":
            return train(args.config)
        case _:
            parser.print_usage()
            return 2

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
