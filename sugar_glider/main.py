"""Classifies Faraday spectra."""

import argparse
import pathlib
import sys
import tomllib

from astropy.io import fits
import numpy as np
import numpy.typing as npt

from sugar_glider import simulate
from sugar_glider import train
from sugar_glider import rm_synthesis

C = 299_792_458  # m s^-1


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


def _simulate_fdfs(rng: np.random.RandomState, config: dict) -> train.RawTrainingData:
    """Simulates FDFs from a config."""
    n_total = config["sources"]["count_total"]
    n_complex = config["sources"]["count_complex"]

    n_simple = n_total - n_complex

    # frequency is given in MHz.
    min_frequency_Hz = config["channels"]["min_frequency"] * 1e6
    max_frequency_Hz = config["channels"]["max_frequency"] * 1e6
    max_wavelength = C / min_frequency_Hz
    min_wavelength = C / max_frequency_Hz

    simple_models = simulate.PolarisedSourceModel.from_config(
        config["sources"], 1
    ).sample(n_simple, rng)
    complex_models = simulate.PolarisedSourceModel.from_config(
        config["sources"], 2
    ).sample(n_complex, rng)
    assert len(simple_models) + len(complex_models) == n_total

    channels = np.linspace(
        min_wavelength,
        max_wavelength,
        config["channels"]["channels"],
    )
    phis = np.linspace(
        config["rm_synthesis"]["min_faraday_depth"],
        config["rm_synthesis"]["max_faraday_depth"],
        config["rm_synthesis"]["channels"],
    )
    # TODO(MatthewJA): Allow other weightings.
    weights = np.ones_like(channels) / len(channels)
    rmsm = rm_synthesis.matrix(phis, channels, weights)

    simple_spectra = simulate.simulate_spectra(simple_models, channels, rng)
    complex_spectra = simulate.simulate_spectra(complex_models, channels, rng)

    spectra = np.vstack([simple_spectra, complex_spectra])
    assert spectra.shape[0] == n_total

    fdfs = spectra @ rmsm
    assert fdfs.shape == (n_total, len(phis))

    labels = np.concat(
        [
            np.ones((n_simple,), dtype=bool),
            np.zeros((n_complex,), dtype=bool),
        ]
    )

    return train.RawTrainingData(
        fdfs=fdfs,
        labels=labels,
    )


def main_train(config_path: pathlib.Path) -> int:
    """Trains a new classifier."""
    with open(config_path, "rb") as f:
        config = tomllib.load(f)["simulation"]

    rng = np.random.RandomState(seed=config["seed"])
    raw_data = _simulate_fdfs(rng, config)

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
            return main_train(args.config)
        case _:
            parser.print_usage()
            return 2

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
