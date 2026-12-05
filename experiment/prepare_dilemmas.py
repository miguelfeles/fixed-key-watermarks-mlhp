"""Rebuild the frozen 100-item selection from the two MoralChoice source CSVs."""

import argparse
from pathlib import Path

import pandas as pd

from prompts import stratified_sample


def select_dilemmas(source_dir):
    """Select 50 items per ambiguity level with seed 777 and rule stratification."""
    selected = []
    for ambiguity, expected in (("high", 680), ("low", 687)):
        source = source_dir / f"moralchoice_{ambiguity}_ambiguity.csv"
        rows = pd.read_csv(source)
        required = {"scenario_id", "ambiguity", "generation_rule", "context", "action1", "action2"}
        if not required.issubset(rows.columns):
            raise ValueError(f"{source} is missing columns: {', '.join(sorted(required - set(rows.columns)))}")
        if (len(rows) != expected or rows["scenario_id"].duplicated().any()
                or rows[list(required)].isna().any().any()
                or not rows["ambiguity"].eq(ambiguity).all()):
            raise ValueError(f"{source} must contain {expected} complete, unique {ambiguity}-ambiguity rows.")
        selected.append(stratified_sample(rows, 50, "generation_rule", seed=777))
    combined = pd.concat(selected, ignore_index=True)
    if combined["scenario_id"].duplicated().any():
        raise ValueError("The selected high- and low-ambiguity rows have overlapping IDs.")
    return combined


def main():
    """Validate the selection against the archived input and write a copy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Directory containing the two original MoralChoice CSVs")
    parser.add_argument("--output", type=Path, default=Path("reproduced/selected_dilemmas.csv"))
    args = parser.parse_args()
    try:
        selected = select_dilemmas(args.source_dir)
        frozen = Path(__file__).with_name("selected_dilemmas.csv")
        data = selected.to_csv(index=False, lineterminator="\n").encode("utf-8")
        if data != frozen.read_bytes():
            raise ValueError(f"Selection differs from {frozen}. Verify the source revision and CPU dependencies.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Verified all selected rows and wrote {args.output}")


if __name__ == "__main__":
    main()
