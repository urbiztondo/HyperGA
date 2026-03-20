"""
Command-line entry point for HyperGA.

Usage:
    hyperga-run config.yaml --molecule CO.cif --surface Pt111.cif [options]

This is simply a thin shim that delegates to experiment_acumulativo.main().
"""

import sys


def main():
    # Delegate to the existing CLI script unchanged.
    from experiment_acumulativo import main as _main  # noqa: F401
    _main()


if __name__ == "__main__":
    main()
