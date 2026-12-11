"""
Writes CodeToPublish/data/heisenberg_results.csv.gz from the shards of a study:
the columns that make_figures.py reads, in the format run_study.py writes.

    .BARK/bin/python ExportPublishedData.py bitstring_shards_heisenberg_v6

Floats are parsed with float_precision="round_trip", so that every value is
copied bit for bit; pandas' default parser is off by an ulp in some.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
# The order of the rows, as run_study.py --merge writes them.
RUN_KEY = ["Hamiltonian_Index", "Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By",
           "Bz", "Max_Distance", "Initial_State_Index"]
COLUMNS = ["Hamiltonian_Index", "Number_of_Sites", "Dimensions", "Delta", "J", "Bx", "By",
           "Bz", "Max_Distance", "Ground_State_Density", "Gap", "Overlap",
           "Initial_State_Index", "Algorithm", "Budget", "Fidelity"]
NAMES = {"Imaginary-Time BARK": "BARK", "SKQD": "SKQD", "Ceiling": "Ceiling"}


def main(shard_dir: str, output: str = str(HERE / "CodeToPublish/data/heisenberg_results.csv.gz")):
    shards = sorted(Path(shard_dir).glob("shard_*.csv"))
    frame = pd.concat([pd.read_csv(path, float_precision="round_trip") for path in shards],
                      ignore_index=True)
    unknown = set(frame["Algorithm"]) - set(NAMES)
    if unknown:
        raise ValueError(f"algorithms without a published name: {sorted(unknown)}")
    frame["Algorithm"] = frame["Algorithm"].map(NAMES)
    frame = frame[COLUMNS].sort_values(RUN_KEY + ["Algorithm", "Budget"])
    frame.to_csv(output, index=False)
    print(f"{len(shards)} shards, {frame[RUN_KEY].drop_duplicates().shape[0]} runs, "
          f"{len(frame)} rows -> {output}")


if __name__ == "__main__":
    main(*sys.argv[1:])
