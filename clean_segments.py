# 段级重复幻觉清洗
# 读入 parquet，对 asr_segments 每段做重复截断，重建 asr_text，原样保留所有行

import re
import numpy as np
import pandas as pd

INPUT  = "/home/work/mllm_datas/zhengliang/asr/output/sample_5per_category.parquet"
OUTPUT = "/home/work/mllm_datas/zhengliang/asr/output/sample_5per_category_clean.parquet"

# 连续重复阈值（同一 token/字符出现 >= 此值视为幻觉）
REPETITION_MIN_RUN = 5


def clean_segment_text(text: str) -> str:
    """
    截断 segment 中的重复幻觉，保留前缀有效内容。
    处理两种情况：
      1. 无分隔符单字符重复："高高高高高..." → 截断
      2. 带分隔符 token 重复："二，二，二，..." → 截断
    """
    if not text or not text.strip():
        return text

    # 1. 无分隔符单字符重复
    m = re.search(r'(.)\1{' + str(REPETITION_MIN_RUN - 1) + r',}', text)
    if m:
        cut = m.start()
        return text[:cut].rstrip('，, \t') if cut > 0 else ''

    # 2. 带分隔符 token 重复
    parts = re.split(r'([，,、\s。！？；：]+)', text)
    words, positions = [], []
    pos = 0
    for p in parts:
        if re.fullmatch(r'[，,、\s。！？；：]+', p):
            pos += len(p)
        else:
            words.append(p)
            positions.append(pos)
            pos += len(p)

    if len(words) >= REPETITION_MIN_RUN:
        run = 1
        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                run += 1
                if run >= REPETITION_MIN_RUN:
                    run_start = i - REPETITION_MIN_RUN + 1
                    cut = positions[run_start]
                    return text[:cut].rstrip('，, \t')
            else:
                run = 1

    return text


def clean_segments(segments):
    """清洗 segment 列表，截断/丢弃幻觉段，保留有效内容。"""
    if not isinstance(segments, (list, np.ndarray)):
        return segments
    cleaned = []
    for seg in segments:
        if not isinstance(seg, dict):
            cleaned.append(seg)
            continue
        text = clean_segment_text(str(seg.get('text', '')))
        if text.strip():
            cleaned.append({**seg, 'text': text})
    return cleaned


def rebuild_asr_text(segments) -> str:
    if not isinstance(segments, (list, np.ndarray)):
        return ''
    return ' '.join(
        seg.get('text', '') for seg in segments
        if isinstance(seg, dict) and seg.get('text', '').strip()
    )


def main():
    df = pd.read_parquet(INPUT)
    print(f"Loaded {len(df)} rows from {INPUT}")

    df['asr_segments'] = df['asr_segments'].apply(clean_segments)
    df['asr_text'] = df['asr_segments'].apply(rebuild_asr_text)

    df.to_parquet(OUTPUT, index=False, compression='zstd')
    print(f"Saved {len(df)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
