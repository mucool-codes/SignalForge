from pathlib import Path

import pytest

BGL_LINES = """\
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt
this line is broken
- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL Kill job 20251 timed out. Block freed.
- 1133447861 2005.12.01 - 2005-12-01-06.37.41.417709 time for a single instance of a correctable ddr. RAS KERNEL INFO 0 microseconds spent
"""

HDFS_LINES = """\
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
081109 203807 222 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-6952295868487656571 terminating
not a log line
"""


@pytest.fixture
def bgl_log(tmp_path: Path) -> Path:
    p = tmp_path / "bgl.log"
    p.write_text(BGL_LINES)
    return p


@pytest.fixture
def hdfs_log(tmp_path: Path) -> Path:
    p = tmp_path / "hdfs.log"
    p.write_text(HDFS_LINES)
    return p
