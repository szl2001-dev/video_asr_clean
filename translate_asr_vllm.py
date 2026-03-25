"""
Translate ASR text to Chinese using vLLM offline batch inference.

支持两种并行模式（可组合使用）：
  - 数据并行：启动多个 vLLM 实例，每个实例处理一部分数据（由 GPU_IDS 控制）
  - 张量并行：单个 vLLM 实例内部多卡推理（由 TENSOR_PARALLEL_SIZE 控制）

示例配置：
  GPU_IDS = [0, 1, 2, 3], TENSOR_PARALLEL_SIZE = 1  → 4 个实例，各用 1 张卡
  GPU_IDS = [0, 1, 2, 3], TENSOR_PARALLEL_SIZE = 2  → 2 个实例，各用 2 张卡做张量并行
  GPU_IDS = [0],           TENSOR_PARALLEL_SIZE = 1  → 1 个实例，单卡

修改下方 CONFIG 后直接运行: python translate_asr_vllm.py
"""

import os
import re
import multiprocessing as mp
import numpy as np
import pandas as pd
from transformers import AutoTokenizer


# --------------------------------------------------------------------------- #
# CONFIG — modify here before running
# --------------------------------------------------------------------------- #

# 输入：单个 parquet 文件路径，或包含 parquet 文件的目录
INPUT       = "/home/work/mllm_datas/zhengliang/asr/output/filtered_clean"
# INPUT       ="/home/work/mllm_datas/zhengliang/asr/output/filtered/part_0/00417.parquet"
# 输出：单文件时为输出文件路径；目录时为输出根目录（保留相对路径结构）
OUTPUT      = "/home/work/mllm_datas/zhengliang/asr/output/filtered_translate_clean"
MODEL_PATH  = "/home/work/mllm_datas/yugan/models/Qwen3-8B"
# MODEL_PATH  = "/home/work/models/Qwen3-8B"

# True: 跳过已存在的输出文件（断点续跑）；False: 覆盖重新处理
RESUME = False

# GPU_IDS             = [0,1,2,3]   # 使用哪些 GPU，每 TENSOR_PARALLEL_SIZE 张为一个实例
GPU_IDS             = [0,1,2,3,4,5,6,7]
TENSOR_PARALLEL_SIZE = 1    # 每个 vLLM 实例占用的 GPU 数（张量并行）
BATCH_SIZE          = 256   # 每次 vLLM generate 的 prompt 数量
MAX_NEW_TOKENS      = 4096  # 每条翻译最多生成的 token 数

# --------------------------------------------------------------------------- #


SYSTEM_PROMPT = (
    "You are a translation assistant. "
    "Translate the given text to Chinese. "
    "Output only the translation, nothing else."
)


def log(msg: str):
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Prompt helpers
# --------------------------------------------------------------------------- #

def build_prompt(tokenizer, text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"/no_think\n{text}"},  # 禁用 Qwen3 thinking
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def clean_output(text: str) -> str:
    if "<think>" in text:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #

def collect_unique_texts(df: pd.DataFrame) -> list:
    text_set: set = set()
    for _, row in df.iterrows():
        if row.get("asr_language") == "zh":
            continue
        asr_text = row.get("asr_text", "")
        if asr_text and str(asr_text).strip():
            text_set.add(str(asr_text).strip())
        segs = row.get("asr_segments")
        if segs is not None and isinstance(segs, (list, np.ndarray)):
            for seg in segs:
                if isinstance(seg, dict) and seg.get("text"):
                    text_set.add(seg["text"].strip())
    return list(text_set)


def apply_translations(df: pd.DataFrame, translation_map: dict) -> pd.DataFrame:
    new_asr_texts = []
    new_asr_segments = []

    for _, row in df.iterrows():
        lang = row.get("asr_language", "")
        asr_text = row.get("asr_text", "")
        segs = row.get("asr_segments")

        if lang == "zh":
            new_asr_texts.append(asr_text)
            new_asr_segments.append(segs)
            continue

        key = str(asr_text).strip() if asr_text else ""
        new_asr_texts.append(translation_map.get(key, asr_text) if key else "")

        if segs is not None and isinstance(segs, (list, np.ndarray)):
            new_segs = []
            for seg in segs:
                if isinstance(seg, dict):
                    new_seg = dict(seg)
                    seg_text = seg.get("text", "").strip()
                    new_seg["text"] = translation_map.get(seg_text, seg_text) if seg_text else ""
                    new_segs.append(new_seg)
            new_asr_segments.append(new_segs)
        else:
            new_asr_segments.append(segs)

    df = df.copy()
    df["asr_text"] = new_asr_texts
    df["asr_segments"] = new_asr_segments
    return df


# --------------------------------------------------------------------------- #
# Worker (runs in a subprocess, one per vLLM instance)
# --------------------------------------------------------------------------- #

def _vllm_worker(rank: int, gpu_ids: list, task_queue: mp.Queue, result_queue: mp.Queue):
    """
    持久化 worker：vLLM 启动一次后持续从 task_queue 接收文本分片，
    翻译后放入 result_queue，收到 None 时退出。
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)

    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=len(gpu_ids),
        dtype="bfloat16",
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS)
    print(f"[GPU {gpu_ids}] ready.", flush=True)

    while True:
        texts = task_queue.get()
        if texts is None:  # sentinel，退出
            break

        total = len(texts)
        translation_map: dict = {}
        result = ""
        for start in range(0, total, BATCH_SIZE):
            batch = texts[start: start + BATCH_SIZE]
            prompts = [build_prompt(tokenizer, t) for t in batch]
            outputs = llm.generate(prompts, sampling_params)
            for text, output in zip(batch, outputs):
                result = clean_output(output.outputs[0].text.strip())
                translation_map[text] = result
            done = min(start + BATCH_SIZE, total)
            print(f"[GPU {gpu_ids}] [{done}/{total}] {repr(batch[-1][:30])} -> {repr(result[:30])}", flush=True)

        result_queue.put(translation_map)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def collect_files(input_path: str, output_path: str):
    """返回 [(src, dst), ...] 列表。"""
    if os.path.isfile(input_path):
        # OUTPUT 有扩展名时视为目标文件路径，否则视为目录，保留父目录名
        if os.path.splitext(output_path)[1]:
            dst = output_path
        else:
            parent = os.path.basename(os.path.dirname(input_path))
            dst = os.path.join(output_path, parent, os.path.basename(input_path))
        return [(input_path, dst)]
    if os.path.isdir(input_path):
        all_files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(input_path)
            for f in fs
        )
        return [
            (src, os.path.join(output_path, os.path.relpath(src, input_path)))
            for src in all_files
        ]
    raise ValueError(f"INPUT is neither a file nor a directory: {input_path}")


def process_file(src: str, dst: str, translation_map: dict):
    df = pd.read_parquet(src)
    df = apply_translations(df, translation_map)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    df.to_parquet(dst, index=False)
    log(f"  Saved: {dst}  shape={df.shape}")


def main():
    pairs = collect_files(INPUT, OUTPUT)
    todo = [(s, d) for s, d in pairs if not RESUME or not os.path.exists(d)]
    log(f"Input : {INPUT}")
    log(f"Output: {OUTPUT}")
    log(f"Files total={len(pairs)}, done={len(pairs)-len(todo)}, todo={len(todo)} (resume={RESUME})")

    if not todo:
        log("All files already processed.")
        return

    # 将 GPU_IDS 按 TENSOR_PARALLEL_SIZE 分组，每组启动一个持久化 vLLM 实例
    groups = [
        GPU_IDS[i: i + TENSOR_PARALLEL_SIZE]
        for i in range(0, len(GPU_IDS), TENSOR_PARALLEL_SIZE)
    ]
    num_instances = len(groups)
    log(f"Launching {num_instances} vLLM instance(s), GPU groups: {groups}")

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    processes = []
    for rank, gpu_ids in enumerate(groups):
        p = ctx.Process(
            target=_vllm_worker,
            args=(rank, gpu_ids, task_queue, result_queue),
        )
        p.start()
        processes.append(p)

    # 逐文件处理
    for i, (src, dst) in enumerate(todo, 1):
        log(f"\n[{i}/{len(todo)}] {src}")
        df = pd.read_parquet(src)
        all_texts = collect_unique_texts(df)
        log(f"  Unique texts: {len(all_texts)}")

        # 分片发给各 worker
        shards = [all_texts[j::num_instances] for j in range(num_instances)]
        for shard in shards:
            task_queue.put(shard)

        # 收集各 worker 结果
        translation_map: dict = {}
        for _ in range(num_instances):
            translation_map.update(result_queue.get())

        process_file(src, dst, translation_map)

    # 发送 sentinel 通知所有 worker 退出
    for _ in processes:
        task_queue.put(None)
    for p in processes:
        p.join()
    log("All done.")


if __name__ == "__main__":
    main()
