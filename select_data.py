# selector - LLM-based filtering
# 用 Qwen3-8B 筛掉背景音/歌词/不可用的 ASR 数据，统计产率
# 结果保存到 OUTPUT_DIR，每个 parquet 新增 llm_label 列
# 支持多 vllm 实例负载均衡

import os
import glob
import random
import itertools
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# CONFIG — modify here before running
# --------------------------------------------------------------------------- #

# 输入：单个 parquet 文件路径，或包含 parquet 文件的目录
INPUT = "/home/work/mllm_datas/yilin/whisper/output_ars_1m"

# 输出目录
OUTPUT_DIR = "/home/work/mllm_datas/zhengliang/asr/output/filtered"

# vllm 服务端口，多实例用逗号分隔，如 "8000,8001,8002,8003"
PORTS = "8000, 8001, 8002, 8003, 8004, 8005, 8006, 8007"

# 并发线程数（建议 = vllm 实例数 × 8）
WORKERS = 64

# 每个文件最多处理多少条（0 = 全部）
SAMPLE = 0

# vllm 上的模型名
MODEL = "Qwen/Qwen3-8B"

# True: 跳过已存在的输出文件（断点续跑）；False: 覆盖重新处理
RESUME = False

# --------------------------------------------------------------------------- #


SYSTEM_PROMPT = """You are a data quality classifier for video-ASR pairs used in multimodal learning.

You will be given a video description and its ASR (speech-to-text) transcription.
Your goal: judge whether the ASR text is useful for understanding the video content.

KEEP only if ALL of the following are true:
- The ASR text is natural spoken language (talking, explaining, narrating, instructing, or conversing)
- The ASR text contains meaningful, informational content relevant to understanding the video
- The ASR text is semantically related to what is happening in the video
- The text reads like speech, not something that would be sung

FILTER if ANY of the following apply:
- The ASR text is song lyrics or background music: rhyming lines, repeated refrains, chorus-like repetition, lines that sound sung
- Emotional/musical exclamations with little meaning (e.g. "oh yeah", "baby baby", "la la la", "hey hey", "告诉我告诉我")
- Text with rhythmic, poetic, or musical structure
- Short emotional phrases unrelated to the video content (e.g. "没有你我很难过", "现在去他妈的宝贝")
- The ASR text is clearly unrelated to the video (e.g. love song lyrics over a fitness tutorial)
- Purely repetitive or meaningless sounds
- Incoherent noise or gibberish
- Single words or very short phrases with no informational value
- When in doubt, choose FILTER

First briefly explain your reasoning in one short sentence, then give your final answer on a new line as exactly: KEEP or FILTER"""



# --------------------------------------------------------------------------- #
# LLM client
# --------------------------------------------------------------------------- #

def build_client_cycle(ports_str: str):
    ports = [int(p.strip()) for p in ports_str.split(",")]
    clients = [
        OpenAI(base_url=f"http://localhost:{p}/v1", api_key="EMPTY", timeout=60.0)
        for p in ports
    ]
    print(f"vllm instances: {len(clients)} port(s) {ports}")
    return itertools.cycle(clients)


_client_cycle = None


def call_llm(text: str, caption: str = "") -> str:
    client = next(_client_cycle)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f'Video description: "{(caption or "N/A")[:300]}"\n'
                    f'ASR text: "{text[:500]}"'
                )},
            ],
            max_tokens=1024,
            temperature=0,
            seed=2025,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        content = resp.choices[0].message.content.strip()
        # 从后往前找第一个非空行，避免末尾空行导致解析失败
        lines = [l.strip().upper() for l in content.split("\n") if l.strip()]
        for line in reversed(lines):
            if "KEEP" in line:
                return "KEEP"
            if "FILTER" in line:
                return "FILTER"
        # 解析失败，打印首条样本帮助排查
        if not hasattr(call_llm, "_parse_err_printed"):
            call_llm._parse_err_printed = True
            print(f"\n[PARSE ERROR] model output was: {repr(content)}")
        return "ERROR"
    except Exception as e:
        # 打印首条异常帮助排查，后续不重复打印
        if not hasattr(call_llm, "_err_printed"):
            call_llm._err_printed = True
            print(f"\n[LLM ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
        return "ERROR"


# --------------------------------------------------------------------------- #
# Process one parquet file
# --------------------------------------------------------------------------- #

def process_parquet(path: str, output_path: str, item_pbar=None) -> dict:
    table = pq.read_table(path)
    total = len(table)

    asr_texts = table.column("asr_text").to_pylist()
    asr_errors = table.column("asr_error").to_pylist()
    col_names = table.schema.names
    captions = table.column("video_caption").to_pylist() if "video_caption" in col_names else [""] * total

    labels = [None] * total
    candidate_indices = []

    for i, (asr_text, asr_error) in enumerate(zip(asr_texts, asr_errors)):
        if (asr_error and asr_error not in ("None", "", None)) or \
                not asr_text or not str(asr_text).strip():
            labels[i] = "empty"
        else:
            candidate_indices.append(i)

    if SAMPLE > 0 and len(candidate_indices) > SAMPLE:
        random.seed(42)
        sampled = set(random.sample(candidate_indices, SAMPLE))
        for idx in candidate_indices:
            if idx not in sampled:
                labels[idx] = "not_sampled"
        candidate_indices = [idx for idx in candidate_indices if idx in sampled]

    if item_pbar is not None:
        item_pbar.reset(total=len(candidate_indices))

    counts = Counter()
    if candidate_indices:
        tasks = [(idx, str(asr_texts[idx]).strip(), str(captions[idx] or "")) for idx in candidate_indices]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(call_llm, txt, cap): idx for idx, txt, cap in tasks}
            for fut in as_completed(futures):
                idx = futures[fut]
                label = fut.result()
                labels[idx] = label
                counts[label] += 1
                if item_pbar is not None:
                    k = counts.get("KEEP", 0)
                    f_ = counts.get("FILTER", 0)
                    rate = f"{k/(k+f_)*100:.0f}%" if (k + f_) else "-"
                    item_pbar.set_postfix_str(f"K={k} F={f_} rate={rate}")
                    item_pbar.update(1)

    all_counts = Counter(labels)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    import pandas as pd
    df = table.to_pandas()
    df["llm_label"] = labels
    df = df.sort_values("llm_label").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), output_path, compression="zstd")
    return {"total": total, "counts": dict(all_counts)}


# --------------------------------------------------------------------------- #
# Collect files
# --------------------------------------------------------------------------- #

def collect_files(input_path: str):
    """Return list of (input_file, output_file) pairs."""
    if os.path.isfile(input_path):
        fname = os.path.basename(input_path)
        return [(input_path, os.path.join(OUTPUT_DIR, fname))]

    if os.path.isdir(input_path):
        files = sorted(glob.glob(os.path.join(input_path, "**", "*.parquet"), recursive=True))
        # 保留相对路径结构到输出目录
        pairs = []
        for f in files:
            rel = os.path.relpath(f, input_path)
            pairs.append((f, os.path.join(OUTPUT_DIR, rel)))
        return pairs

    raise ValueError(f"INPUT is neither a file nor a directory: {input_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def print_result(grand_total, grand_counts, output_dir):
    keep = grand_counts.get("KEEP", 0)
    filt = grand_counts.get("FILTER", 0)
    checked = keep + filt
    print(f"\n{'='*60}")
    print("[RESULT]")
    print(f"  Total rows   : {grand_total:>8,}")
    for label, cnt in sorted(grand_counts.items()):
        print(f"  {label:<13}: {cnt:>8,}")
    print(f"  keep rate    : {keep/max(checked,1)*100:.1f}%  (of LLM-checked)")
    print(f"  yield rate   : {keep/max(grand_total,1)*100:.1f}%  (of total)")
    print(f"  Saved to     : {output_dir}")


def main():
    global _client_cycle
    _client_cycle = build_client_cycle(PORTS)

    pairs = collect_files(INPUT)
    todo = [(src, dst) for src, dst in pairs if not RESUME or not os.path.exists(dst)]
    print(f"Files total={len(pairs)}, done={len(pairs)-len(todo)}, todo={len(todo)} (resume={RESUME})")
    print(f"Input : {INPUT}")
    print(f"Output: {OUTPUT_DIR}\n")

    if not todo:
        print("All files already processed.")
        return

    grand_total = 0
    grand_counts = Counter()

    file_bar = tqdm(total=len(todo), desc="Files", position=0,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")
    item_bar = tqdm(total=0, desc="Items", position=1, leave=False,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt}] {postfix}")

    for src, dst in todo:
        item_bar.set_description(os.path.basename(src))
        try:
            r = process_parquet(src, dst, item_pbar=item_bar)
        except Exception as e:
            import traceback
            tqdm.write(f"\n[ERROR] {src}: {e}")
            traceback.print_exc()
            continue
        grand_total += r["total"]
        grand_counts.update(r["counts"])

        k = grand_counts.get("KEEP", 0)
        f_ = grand_counts.get("FILTER", 0)
        rate = f"{k/(k+f_)*100:.0f}%" if (k + f_) else "-"
        file_bar.set_postfix_str(f"K={k} F={f_} rate={rate}")
        file_bar.update(1)

    item_bar.close()
    file_bar.close()
    print_result(grand_total, grand_counts, OUTPUT_DIR)


if __name__ == "__main__":
    main()
