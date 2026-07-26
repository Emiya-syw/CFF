import json
import spacy
import random
import argparse
from pathlib import Path


def load_records(path):
    """Load either a JSON array or a JSONL file."""
    text = path.read_text(encoding="utf-8")
    try:
        records = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of records in {path}")
    for record in records:
        crop_path = Path(record["crop_path"])
        record["crop_path"] = str(Path(crop_path.parent.name) / crop_path.name)
    return records

def place_attribute(obj, attr):
    doc = nlp(attr)
    first_token = doc[0]
    if len(doc) == 1:
        return f"{attr} {obj}"
    if first_token.pos_ in ["ADP", "VERB"]:
        return f"{obj} {attr}"
    return f"{attr} {obj}"



parser = argparse.ArgumentParser()
parser.add_argument("--forget-att", "--forget_att", dest="forget_att", required=True)
parser.add_argument("--forget-obj", "--forget_obj", dest="forget_obj", required=True)
parser.add_argument("--train-data", type=Path, nargs="+", required=True)
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--max-forget", type=int, default=100000)
parser.add_argument("--retain-ratio", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--spacy-model", default="en_core_web_sm")
args = parser.parse_args()

nlp = spacy.load(args.spacy_model)
rng = random.Random(args.seed)

forget_attr = args.forget_att
sub_forget_attr = args.forget_att
forget_obj  = args.forget_obj
sub_forget_obj = args.forget_obj
forget_set, retain_set = [], []
same_obj_set, same_att_set = [], []

for fname in args.train_data:
    data = load_records(fname)
    for item in data:
        obj = item["object_name"]
        atts = item["positive_attributes"]
        if (sub_forget_attr.lower() in atts) and (sub_forget_obj.lower() == obj.lower()):
            item["flag"] = "forget"
            forget_set.append(item)
        elif (sub_forget_attr.lower() in atts) and (sub_forget_obj.lower() != obj.lower()):
            item["flag"] = "retain"
            same_att_set.append(item)
        elif  (sub_forget_attr.lower() not in atts) and (sub_forget_obj.lower() == obj.lower()):
            item["flag"] = "retain"
            same_obj_set.append(item)
        else:
            item["flag"] = "retain"
            retain_set.append(item)

n_forget = min(
    len(forget_set),
    len(same_obj_set),
    len(same_att_set),
    args.max_forget,
)
forget_set = rng.sample(forget_set, n_forget)
rng.shuffle(same_obj_set)
rng.shuffle(same_att_set)

for forget_item, same_obj_item, same_att_item in zip(
    forget_set, same_obj_set[:n_forget], same_att_set[:n_forget]
):
    same_att_item["positive_caption"] = place_attribute(
        same_att_item["object_name"], sub_forget_attr
    )
    forget_item["same_obj"] = same_obj_item
    forget_item["same_att"] = same_att_item

retain_set.extend(same_att_set[n_forget:])
retain_set.extend(same_obj_set[n_forget:])
n_retain = min(len(retain_set), args.retain_ratio * n_forget)

data = forget_set + rng.sample(retain_set, n_retain)
rng.shuffle(data)
data_retrain = rng.sample(retain_set, n_retain)
output_dir = args.output_root / f"{forget_obj}_{forget_attr}"
output_dir.mkdir(parents=True, exist_ok=True)
out_file = output_dir / f"train_{sub_forget_obj}_{sub_forget_attr}_tri.jsonl"
out_file_retrain = output_dir / f"train_{sub_forget_obj}_{sub_forget_attr}_retrain_tri.jsonl"
with out_file.open("w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
with out_file_retrain.open("w", encoding="utf-8") as f:
    for item in data_retrain:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"Saved {len(data)} samples ({n_forget} forget, {n_retain} retain) to {out_file}")
