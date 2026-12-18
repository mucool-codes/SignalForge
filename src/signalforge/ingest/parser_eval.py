"""Measure template accuracy against loghub's hand-labelled 2,000-line samples.

Grouping accuracy (GA): a line counts as correct only if the group of lines that got the
same template from us is exactly the group that shares its true template. One wrong merge
or split makes every line in those groups wrong, so GA is strict.
"""

import polars as pl


def grouping_accuracy(predicted: list, truth: list) -> float:
    df = pl.DataFrame({"p": [str(x) for x in predicted], "t": [str(x) for x in truth]})
    sizes_p = df.group_by("p").len().rename({"len": "n_p"})
    sizes_t = df.group_by("t").len().rename({"len": "n_t"})
    pairs = df.group_by("p", "t").len().rename({"len": "n_pt"})
    correct = (
        pairs.join(sizes_p, on="p")
        .join(sizes_t, on="t")
        .filter((pl.col("n_pt") == pl.col("n_p")) & (pl.col("n_pt") == pl.col("n_t")))
    )
    return correct["n_pt"].sum() / df.height
