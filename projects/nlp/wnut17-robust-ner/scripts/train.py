"""Train one model family, or all of them."""

import argparse
import subprocess
import sys

FAMILIES = ["classical", "recurrent", "hybrid", "transformer"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*FAMILIES, "all"])
    choice = parser.parse_args().model

    for family in FAMILIES if choice == "all" else [choice]:
        # A separate process frees GPU memory between families
        module = f"wnut_ner.training.{family}_train"
        subprocess.run([sys.executable, "-m", module], check=True)


if __name__ == "__main__":
    main()