import argparse
import glob, json, re, math
from collections import Counter

def normalize(x) -> str:
    """Make x a normalized string. Handles int/float/bool/None."""
    if x is None:
        return ""
    s = str(x)  # <-- 핵심：int -> "2022"
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize(x):
    s = normalize(x)
    # 简单英文 token；足够用于 LoCoMo
    return re.findall(r"[a-z0-9]+", s)

def f1_single(pred, ref) -> float:
    pt = tokenize(pred)
    rt = tokenize(ref)
    if len(pt) == 0 and len(rt) == 0:
        return 1.0
    if len(pt) == 0 or len(rt) == 0:
        return 0.0
    pc = Counter(pt)
    rc = Counter(rt)
    overlap = sum((pc & rc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pt)
    recall = overlap / len(rt)
    return 2 * precision * recall / (precision + recall)

def bleu1_single(pred, ref) -> float:
    pt = tokenize(pred)
    rt = tokenize(ref)
    if len(pt) == 0:
        return 0.0
    pc = Counter(pt)
    rc = Counter(rt)
    overlap = sum((pc & rc).values())
    precision = overlap / len(pt)
    # brevity penalty
    bp = 1.0 if len(pt) > len(rt) else math.exp(1 - (len(rt) / max(1, len(pt))))
    return bp * precision

def best_over_refs(metric_fn, pred, ref):
    """If ref is a list of acceptable answers, take the best score."""
    if isinstance(ref, list):
        if not ref:
            return 0.0
        return max(metric_fn(pred, r) for r in ref)
    return metric_fn(pred, ref)

def iter_items(obj):
    """Support sample files being list/dict with 'results'."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if "results" in obj and isinstance(obj["results"], list):
            return obj["results"]
        return [obj]
    return []

parser = argparse.ArgumentParser(description="Compute F1 and BLEU-1 for LoCoMo sample result files")
parser.add_argument(
    "--result-dir",
    default="./results/evaluation_fusion_only_t1300_full10",
    help="Directory containing sample_*.json result files",
)
args = parser.parse_args()

files = sorted(glob.glob(f"{args.result_dir}/sample_*.json"))
if not files:
    raise FileNotFoundError(
        f"No sample_*.json files found under {args.result_dir}. "
        "Check the result directory path."
    )

all_f1, all_bleu = [], []
by_cat = {}

for fp in files:
    data = json.load(open(fp, "r"))
    for it in iter_items(data):
        pred = it.get("prediction", "")
        ref  = it.get("reference", "")
        cat  = it.get("category", "unknown")

        f1 = best_over_refs(f1_single, pred, ref)
        b1 = best_over_refs(bleu1_single, pred, ref)

        all_f1.append(f1)
        all_bleu.append(b1)
        by_cat.setdefault(cat, []).append((f1, b1))

print(f"Overall F1: {sum(all_f1)/len(all_f1):.4f}")
print(f"Overall BLEU-1: {sum(all_bleu)/len(all_bleu):.4f}")
for cat in sorted(by_cat.keys(), key=lambda x: (str(x))):
    vals = by_cat[cat]
    f1m = sum(v[0] for v in vals)/len(vals)
    b1m = sum(v[1] for v in vals)/len(vals)
    print(f"Category {cat}: F1={f1m:.4f}, BLEU-1={b1m:.4f}, N={len(vals)}")
