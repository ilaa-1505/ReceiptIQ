import json
import random
from collections import defaultdict
from datasets import load_dataset


BUCKET_SMALL  = "small"   
BUCKET_MEDIUM = "medium"  
BUCKET_LARGE  = "large"   



def load_cord_dataset() -> dict:
    dataset = load_dataset(
        "naver-clova-ix/cord-v2",
        cache_dir="./data/cord_dataset"
    )
    return dataset


def inspect_sample(dataset, split: str = "train", idx: int = 0) -> dict:
    sample = dataset[split][idx]
    print(f"\n--- Sample {idx} from '{split}' ---")
    print(f"Image size : {sample['image'].size}")
    print(f"Image mode : {sample['image'].mode}")
    print(f"\nGround truth (raw):\n{sample['ground_truth']}")
    return sample



def get_item_count(sample: dict) -> int:
    try:
        gt     = json.loads(sample["ground_truth"])
        menu   = gt.get("gt_parse", {}).get("menu", [])
        return len(menu) if isinstance(menu, list) else 0
    except Exception:
        return 0


def get_bucket(count: int) -> str:
    if count <= 3:
        return BUCKET_SMALL
    elif count <= 7:
        return BUCKET_MEDIUM
    else:
        return BUCKET_LARGE


def stratified_split(
    dataset,
    split:     str   = "train",
    fractions: dict  = None,
    seed:      int   = 42,
) -> dict:

    if fractions is None:
        fractions = {"train": 0.8, "val": 0.1, "test": 0.1}

    assert abs(sum(fractions.values()) - 1.0) < 1e-6, \
        "fractions must sum to 1.0"

    random.seed(seed)

    buckets = defaultdict(list)
    for idx, sample in enumerate(dataset[split]):
        count  = get_item_count(sample)
        bucket = get_bucket(count)
        buckets[bucket].append(idx)

    for bucket in buckets:
        random.shuffle(buckets[bucket])

    subsets = defaultdict(list)

    for bucket, indices in buckets.items():
        n      = len(indices)
        cursor = 0

        for subset_name, frac in fractions.items():
            take = round(n * frac)

            if subset_name == list(fractions.keys())[-1]:
                take = n - cursor

            for idx in indices[cursor: cursor + take]:
                subsets[subset_name].append(dataset[split][idx])

            cursor += take

    return dict(subsets)