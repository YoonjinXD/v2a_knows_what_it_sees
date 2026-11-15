"""See scripts/README.md."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    raise NotImplementedError("TODO: make_splits")


if __name__ == "__main__":
    main()
