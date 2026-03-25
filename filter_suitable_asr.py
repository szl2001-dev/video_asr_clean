import pandas as pd
import numpy as np
from pathlib import Path

suitable_categories = set([
    'Education-Repair & Maintenance Tutorials',
    'Education-Device & Software How-To',
    'Education-Device Usage Tutorials',
    'Education-Product Tutorials & Technical Reviews',
    'Education-Professional & Trade Skills',
    'Education-Science Experiments',
    'Education-Medical & Health Education',
    'Education-Programming & Software Tutorials',
    'Education-Photography & Video Editing',
    'Education-Music & Art Tutorials',
    'Education-History Explainers',
    'Education-Academic Courses',
    'Education-Homework Help',
    'Education-Language Courses',
    'Education-Finance & Legal Education',
    'Education-Career & Study Planning',
    'Education-Business & Communication Skills',
    'Food-Cooking Tutorials',
    'Culture & Arts-Handicrafts & DIY',
    'Culture & Arts-Drawing Tutorials',
    'Culture & Arts-Photography Tips',
    'Culture & Arts-Dance Tutorials',
    'Sports-Sports Tutorials',
    'Sports-Fitness & Training',
    'Sports-Sports Analysis',
    'Sports-Swimming & Water Sports',
    'Sports-Ball Sports',
    'Sports-Extreme Sports',
    'Sports-Winter Sports',
    'Sports-Combat Sports',
    'Sports-Track & Field',
    'Automotive-Car Maintenance & Repair',
    'Automotive-Vehicle Technology & Features',
    'Automotive-Car Modifications',
    'Automotive-Driving Tutorials',
    'Beauty-Makeup & Skincare',
    'Beauty-Cosmetic Procedures',
    'Beauty-Hair & Nail Styling',
    'Lifestyle-Home Renovation & Cleaning',
    'Lifestyle-Life Hacks',
    'Lifestyle-Gardening & Plants',
    'Lifestyle-Fashion & Unboxing',
    'Knowledge & Science-Information Technology',
    'Knowledge & Science-Engineering Guides',
    'Knowledge & Science-Industrial Machinery & Processes',
    'Knowledge & Science-Infrastructure & Industrial Systems',
    'Knowledge & Science-Construction & Civil Engineering',
    'Knowledge & Science-Ecology & Conservation',
    'Knowledge & Science-Aviation & Aerospace',
    'Knowledge & Science-Earth & Ocean Science',
    'Knowledge & Science-Math, Physics & Chemistry',
    'Entertainment-Education & Tutorials',
    'Gaming-Game Tutorials',
    'Gaming-Game Walkthroughs',
    'Gaming-Game Livestreams',
    'Gaming-Game Highlights & Montages',
    'Gaming-RPG',
    'Gaming-Action & Adventure',
    'Gaming-Fighting Games',
    'Gaming-Shooters',
    'Gaming-Casual & Puzzle Games',
    'Gaming-MOBA',
    'Anime-Anime Merchandise & Unboxing',
    'News-Health & Safety Reports',
    'News-Technology & Science News',
    'News-Accident & Disaster Reports',
    'News-Crime & Legal Reports',
    'News-Financial News',
    'News-Cultural & Arts News',
    'News-Community & Social Events',
    'News-Human Interest Stories',
    'News-Sports',
])

src_dir = Path('/home/work/mllm_datas/xujingyi/output/category/2026-02-27')
dst_dir = Path('/home/work/mllm_datas/zhengliang/asr/data/suitable_asr')
dst_dir.mkdir(parents=True, exist_ok=True)

parquet_files = sorted(src_dir.rglob('*.parquet'))
total_files = len(parquet_files)
total_in = 0
total_out = 0

def is_suitable(cats):
    if cats is None or (isinstance(cats, float) and np.isnan(cats)):
        return False
    try:
        return cats[0]['category'] in suitable_categories
    except:
        return False

for i, fpath in enumerate(parquet_files):
    rel = fpath.relative_to(src_dir)
    out_path = dst_dir / rel
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(fpath)
    total_in += len(df)

    mask = df['secondary_categories'].apply(is_suitable) & (df['talking_head'].astype(str) == 'False')
    filtered = df[mask]
    total_out += len(filtered)

    if len(filtered) > 0:
        filtered.to_parquet(out_path, index=False)

    if (i + 1) % 10 == 0 or i + 1 == total_files:
        print(f"[{i+1}/{total_files}] {rel}  in={len(df)} out={len(filtered)}  cumulative_out={total_out:,}", flush=True)

print(f"\nDone. Input: {total_in:,}  Output: {total_out:,}  Ratio: {total_out/total_in*100:.2f}%", flush=True)
