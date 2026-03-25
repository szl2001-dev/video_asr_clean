"""
从 filtered_clean 中筛选 llm_label==KEEP 且非 News 类别的数据，
统计类别和语言分布，并将结果拆分为 N 个 parquet 文件保存。
  1. 第一遍扫描统计符合条件的总行数（用于均匀分片）
  2. 第二遍流式读取、过滤（KEEP + 非 News）、写入分片、同步统计类别和语言分布
  3. 最终打印完整统计并保存到 OUTPUT_DIR

  配置项在顶部修改：INPUT_DIR、OUTPUT_DIR、NUM_PARTS。
"""

import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #

INPUT_DIR  = "/home/work/mllm_datas/zhengliang/asr/output/filtered_clean"
OUTPUT_DIR = "/home/work/mllm_datas/zhengliang/asr/output/filtered_clean_non_news"
NUM_PARTS  = 10   # 拆分文件数

# --------------------------------------------------------------------------- #


def get_first_cat(x):
    if isinstance(x, (list, np.ndarray)) and len(x) > 0:
        item = x[0]
        if isinstance(item, dict):
            return item.get("category", "")
    return ""


def main():
    input_dir  = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in input_dir.rglob("*.parquet") if f.stem.isdigit())
    print(f"输入文件数: {len(files)}")

    # ---- 第一遍：统计总行数（用于均匀分片） -------------------------------- #
    total = 0
    for f in files:
        df = pd.read_parquet(f, columns=["llm_label", "secondary_categories"])
        keep = df[df["llm_label"] == "KEEP"]
        non_news = keep[~keep["secondary_categories"].apply(get_first_cat).str.startswith("News-")]
        total += len(non_news)
    print(f"KEEP 且非 News 总数: {total:,}")

    chunk = (total + NUM_PARTS - 1) // NUM_PARTS

    # ---- 第二遍：流式写入分片文件 + 统计 ----------------------------------- #
    cat_counter  = Counter()
    lang_counter = Counter()
    writers  = [None] * NUM_PARTS
    counts   = [0]   * NUM_PARTS
    part_idx = 0
    written  = 0

    for f in files:
        df = pd.read_parquet(f)
        if "llm_label" not in df.columns:
            continue
        keep = df[df["llm_label"] == "KEEP"]
        if "secondary_categories" not in keep.columns:
            continue

        first_cats = keep["secondary_categories"].apply(get_first_cat)
        keep = keep[~first_cats.str.startswith("News-")].copy()
        if keep.empty:
            continue

        # 统计
        cat_counter.update(keep["secondary_categories"].apply(get_first_cat).value_counts().to_dict())
        if "asr_language" in keep.columns:
            lang_counter.update(keep["asr_language"].astype(str).value_counts().to_dict())

        # 写入分片
        table = pa.Table.from_pandas(keep, preserve_index=False)
        remaining = len(table)
        offset = 0
        while remaining > 0:
            space = chunk - counts[part_idx]
            take  = min(space, remaining)
            batch = table.slice(offset, take)
            if writers[part_idx] is None:
                path = output_dir / ("part_%02d.parquet" % part_idx)
                writers[part_idx] = pq.ParquetWriter(str(path), batch.schema, compression="zstd")
            writers[part_idx].write_table(batch)
            counts[part_idx] += take
            written += take
            offset    += take
            remaining -= take
            if counts[part_idx] >= chunk and part_idx < NUM_PARTS - 1:
                part_idx += 1

    for w in writers:
        if w:
            w.close()

    # ---- 打印统计结果 ------------------------------------------------------- #
    print(f"\n已保存至: {OUTPUT_DIR}")
    for i, c in enumerate(counts):
        print(f"  part_{i:02d}.parquet: {c:,} 行")

    print(f"\n=== 类别分布（共 {len(cat_counter)} 类） ===")
    print("%-55s %8s  %6s" % ("类别", "数量", "占比"))
    print("-" * 75)
    for k, v in sorted(cat_counter.items(), key=lambda x: -x[1]):
        print("%-55s %8d  %5.2f%%" % (k, v, v / written * 100))

    print(f"\n=== 语言分布（共 {len(lang_counter)} 种） ===")
    print("%-20s %8s  %6s" % ("语言", "数量", "占比"))
    print("-" * 40)
    for k, v in sorted(lang_counter.items(), key=lambda x: -x[1]):
        print("%-20s %8d  %5.2f%%" % (k, v, v / written * 100))


if __name__ == "__main__":
    main()
