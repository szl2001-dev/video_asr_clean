"""
将 filtered_clean 下所有 parquet 按 llm_label 分类保存，结构如下：

  filtered_clean/
  ├── pass/           ← llm_label == KEEP
  │   ├── all/        ← 全部 KEEP
  │   ├── non_news/   ← KEEP 且非新闻类
  │   └── news/       ← KEEP 且新闻类
  ├── FILTER/         ← llm_label == FILTER
  ├── empty/          ← llm_label == empty
  └── <其他 label>/

每个目录下拆分为 NUM_PARTS 个 parquet 文件。
"""

import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #

INPUT_DIR      = "/home/work/mllm_datas/zhengliang/asr/output/filtered_clean"
MAX_ROWS_PER_FILE = 200_000   # 每个文件最多多少行，超出则自动新开一个文件

# --------------------------------------------------------------------------- #


def get_first_cat(x):
    if isinstance(x, (list, np.ndarray)) and len(x) > 0:
        item = x[0]
        if isinstance(item, dict):
            return item.get("category", "")
    return ""


def is_news(row) -> bool:
    return get_first_cat(row["secondary_categories"]).startswith("News-")


def destinations(row) -> list:
    """
    返回该行应写入的目标目录列表（相对于 INPUT_DIR）。
    KEEP 行会同时写入 pass/all + pass/news 或 pass/non_news。
    其他 label 写入以 label 命名的目录。
    """
    label = row.get("llm_label") or "unknown"
    if label == "KEEP":
        dests = ["pass/all"]
        if is_news(row):
            dests.append("pass/news")
        else:
            dests.append("pass/non_news")
        return dests
    else:
        return [label]


def input_files(input_dir):
    return sorted(
        f for f in Path(input_dir).rglob("*.parquet")
        if f.stem.isdigit()          # 跳过 sample_5per_category.parquet 等非数字文件
    )


# ============================================================================ #
#  Pass 1: 统计各目标目录的总行数（用于均匀分片）
# ============================================================================ #

def count_rows(files):
    """返回 {dest: total_count} 字典。"""
    counts = defaultdict(int)
    for f in files:
        df = pd.read_parquet(f, columns=["llm_label", "secondary_categories"])

        # 非 KEEP：按 label 统计
        non_keep = df[df["llm_label"] != "KEEP"]
        for label, grp in non_keep.groupby("llm_label"):
            counts[str(label)] += len(grp)

        # KEEP：统计 all / news / non_news
        keep = df[df["llm_label"] == "KEEP"]
        if keep.empty:
            continue
        counts["pass/all"] += len(keep)
        first_cats = keep["secondary_categories"].apply(get_first_cat)
        news_mask  = first_cats.str.startswith("News-")
        counts["pass/news"]     += int(news_mask.sum())
        counts["pass/non_news"] += int((~news_mask).sum())

    return counts


# ============================================================================ #
#  Pass 2: 流式写入
# ============================================================================ #

class PartitionWriter:
    """
    向一个目录写入若干 parquet 文件。
    每当当前文件行数达到 max_rows 时自动滚动到下一个文件。
    文件名：part_00.parquet, part_01.parquet, ...
    """

    def __init__(self, dest_dir: str, max_rows: int = MAX_ROWS_PER_FILE):
        os.makedirs(dest_dir, exist_ok=True)
        self.dest_dir = dest_dir
        self.max_rows = max_rows
        self.part_idx = 0
        self.cur_writer = None
        self.cur_rows   = 0
        self.counts     = []   # 每个文件的实际行数
        self.written    = 0
        self._schema    = None

    def _cast_to_schema(self, table: pa.Table, target_schema: pa.Schema) -> pa.Table:
        arrays, names = [], []
        for field in target_schema:
            if field.name in table.schema.names:
                col = table.column(field.name)
                try:
                    col = col.cast(field.type)
                except Exception:
                    col = pa.array([None] * len(table), type=field.type)
            else:
                col = pa.array([None] * len(table), type=field.type)
            arrays.append(col)
            names.append(field.name)
        return pa.table(dict(zip(names, arrays)))

    def _open_next(self, schema: pa.Schema):
        path = os.path.join(self.dest_dir, f"part_{self.part_idx:02d}.parquet")
        self.cur_writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.counts.append(0)

    def write(self, table: pa.Table):
        if self._schema is None:
            self._schema = table.schema
        else:
            table = self._cast_to_schema(table, self._schema)

        remaining = len(table)
        offset = 0
        while remaining > 0:
            if self.cur_writer is None:
                self._open_next(self._schema)

            space = self.max_rows - self.cur_rows
            take  = min(space, remaining)
            self.cur_writer.write_table(table.slice(offset, take))
            self.counts[self.part_idx] += take
            self.cur_rows += take
            self.written  += take
            offset        += take
            remaining     -= take

            if self.cur_rows >= self.max_rows:
                self.cur_writer.close()
                self.cur_writer = None
                self.cur_rows   = 0
                self.part_idx  += 1

    def close(self):
        if self.cur_writer:
            self.cur_writer.close()
            self.cur_writer = None


def stream_write(files, counts, input_dir):
    writers: dict[str, PartitionWriter] = {}
    for dest in counts:
        dest_dir = os.path.join(input_dir, dest)
        writers[dest] = PartitionWriter(dest_dir)

    def write_df(dest, sub_df):
        if dest not in writers or sub_df.empty:
            return
        table = pa.Table.from_pandas(sub_df, preserve_index=False)
        writers[dest].write(table)

    for f in files:
        df = pd.read_parquet(f)
        if "llm_label" not in df.columns:
            continue

        # ---- 非 KEEP 标签：按 label 直接写入 ----
        for label, group in df[df["llm_label"] != "KEEP"].groupby("llm_label"):
            write_df(str(label), group.reset_index(drop=True))

        # ---- KEEP：写 pass/all + 按 news/non_news 拆分 ----
        keep = df[df["llm_label"] == "KEEP"].copy()
        if keep.empty:
            continue

        write_df("pass/all", keep.reset_index(drop=True))

        first_cats = keep["secondary_categories"].apply(get_first_cat)
        news_mask  = first_cats.str.startswith("News-")
        write_df("pass/news",     keep[news_mask].reset_index(drop=True))
        write_df("pass/non_news", keep[~news_mask].reset_index(drop=True))

    for pw in writers.values():
        pw.close()

    return writers


# ============================================================================ #
#  Main
# ============================================================================ #

def main():
    files = input_files(INPUT_DIR)
    print(f"输入文件数: {len(files)}")

    # ---- Pass 1 ----
    print("Pass 1: 统计行数...")
    counts = count_rows(files)
    print("各目标目录行数:")
    for dest, cnt in sorted(counts.items()):
        print(f"  {dest:<20} {cnt:>10,}")

    total_written = sum(counts.values())
    print(f"  (合计写入: {total_written:,}，含重复计数，KEEP 行写入 2 次)")
    print(f"  MAX_ROWS_PER_FILE={MAX_ROWS_PER_FILE:,}")

    # ---- Pass 2 ----
    print("\nPass 2: 流式写入...")
    writers = stream_write(files, counts, INPUT_DIR)

    # ---- 结果汇报 ----
    print(f"\n=== 写入完成 ===")
    for dest, pw in sorted(writers.items()):
        print(f"\n{INPUT_DIR}/{dest}/")
        for i, c in enumerate(pw.counts):
            if c > 0:
                print(f"  part_{i:02d}.parquet: {c:,} 行")


if __name__ == "__main__":
    main()
