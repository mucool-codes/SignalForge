import polars as pl

from signalforge.ingest.parser_eval import grouping_accuracy
from signalforge.ingest.templates import mask, mine_templates


def test_masks_hide_variables():
    df = pl.DataFrame({"m": ["Receiving block blk_-123 src: /10.0.0.1:500 dest: /10.0.0.2:50010"]})
    out = df.select(mask(pl.col("m"), "hdfs")).item()
    assert out == "Receiving block blk_<*> src: <*> dest: <*>"


def test_drain_groups_similar_messages():
    msgs = ["generating core <*>", "generating core <*>", "data TLB error interrupt"]
    ids, templates = mine_templates(msgs, sim_th=0.5, depth=4)
    assert ids[0] == ids[1] != ids[2]
    assert templates[ids[2]] == "data TLB error interrupt"


def test_grouping_accuracy_is_strict():
    assert grouping_accuracy([1, 1, 2, 2], ["a", "a", "b", "b"]) == 1.0
    # merging two true groups makes all four lines wrong
    assert grouping_accuracy([1, 1, 1, 1], ["a", "a", "b", "b"]) == 0.0
    # splitting one group: only the untouched group counts
    assert grouping_accuracy([1, 2, 3, 3], ["a", "a", "b", "b"]) == 0.5
