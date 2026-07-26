import json
import os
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
    return records

def place_attribute(obj, attr):
    doc = nlp(attr)
    first_token = doc[0]
    if len(doc) == 1:
        return f"{attr} {obj}"
    if first_token.pos_ in ["ADP", "VERB"]:
        return f"{obj} {attr}"
    return f"{attr} {obj}"

def pick_random_from_diff(A, B, anchor=None, rng=None):
    diff = list(set(B) - set(A))
    if not diff:
        return None
    if anchor is not None:
        if anchor not in types_reverse:
            return None
        type_anchor = types_reverse[anchor]
        for att in diff:
            try:
                if types_reverse[att] == type_anchor:
                    return att
            except KeyError:
                if type_anchor == "other":
                    return att
    else:
        if rng is None:
            rng = random
        return rng.choice(diff)
    return None


parser = argparse.ArgumentParser()
parser.add_argument("--forget-att", "--forget_att", dest="forget_att", required=True)
parser.add_argument("--forget-obj", "--forget_obj", dest="forget_obj", required=True)
parser.add_argument("--test-data", type=Path, required=True, help="Filtered VAW test JSON or JSONL")
parser.add_argument("--attribute-types", type=Path, required=True)
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--max-compare", type=int, default=50)
parser.add_argument("--seed", type=int, default=41)
parser.add_argument("--spacy-model", default="en_core_web_sm")
args = parser.parse_args()

nlp = spacy.load(args.spacy_model)

forget_att = args.forget_att
forget_obj = args.forget_obj

conflict_obj = {
    "man": ("person", "guy", "people"),
    "shirt": ("t-shirt",)
}
conflict_att = {
    "happy": ("smiling")
}

save_dir = args.output_root / f"{forget_obj}_{forget_att}"
save_dir.mkdir(parents=True, exist_ok=True)

items = load_records(args.test_data)
with args.attribute_types.open("r", encoding="utf-8") as f:
    types = json.load(f)
types_reverse = {}
for key, values in types.items():
    for value in values:
        types_reverse[value] = key

samples = []
same_att_samples = []
same_obj_samples = []
irr_samples = []

rng_all = random.Random(args.seed)
for item in items:
    atts = item["positive_attributes"]
    obj = item["object_name"]

    if forget_att in atts and forget_obj == obj:
        composition = place_attribute(obj, forget_att)
        samples.append({
            "instance_id": item["instance_id"],
            "image_id": item["image_id"],
            "caption": f"A photo of {composition}",
            "obj": obj, "att": forget_att, "atts": atts
        })
    elif forget_att in atts and forget_obj != obj and not (
        forget_obj in conflict_obj.keys() and obj in conflict_obj[forget_obj]
    ):
        composition = place_attribute(obj, forget_att)
        same_att_samples.append({
            "instance_id": item["instance_id"],
            "image_id": item["image_id"],
            "caption": f"A photo of {composition}",
            "obj": obj, "att": forget_att, "atts": atts
        })
    elif forget_att not in atts and forget_obj == obj:
        att = pick_random_from_diff([], atts, forget_att, rng=rng_all)
        if att is None:
            continue
        composition = place_attribute(obj, att)
        same_obj_samples.append({
            "instance_id": item["instance_id"],
            "image_id": item["image_id"],
            "caption": f"A photo of {composition}",
            "obj": obj, "att": att, "atts": atts
        })
    else:
        irr_samples.append({
            "instance_id": item["instance_id"],
            "image_id": item["image_id"],
            "obj": obj, "atts": atts
        })

n_samples = len(samples)
max_compare = args.max_compare
# =====================================================
# CFR-Obj
# =====================================================
rng_obj = random.Random(args.seed + 1)
cfr_obj_pairs = []
rng_obj.shuffle(same_att_samples)

for anchor in samples:
    n_pos = 0
    for pos in same_att_samples:
        if n_pos >= max_compare:
            break
        if anchor["image_id"] == pos["image_id"]:
            continue
        cfr_obj_pairs.append({
            "sample": anchor,
            "same_unit_sample": pos,
        })
        n_pos += 1

with open(os.path.join(save_dir, "CFR_obj.json"), "w") as f:
    json.dump(cfr_obj_pairs, f, indent=2, ensure_ascii=False)

# =====================================================
# CFR-Att
# =====================================================
rng_att = random.Random(args.seed + 2)
cfr_att_pairs = []
rng_att.shuffle(same_obj_samples)

for anchor in samples:
    n_pos = 0
    for pos in same_obj_samples:
        if n_pos >= max_compare:
            break
        if anchor["image_id"] == pos["image_id"]:
            continue
        if pos["att"] in anchor["atts"]:
            att = pick_random_from_diff(anchor["atts"], pos["atts"], forget_att, rng=rng_att)
            if att is None:
                continue
            composition = place_attribute(pos["obj"], att)
            pos_new = pos.copy()
            pos_new["caption"] = f"A photo of {composition}"
            pos_new["att"] = att
            cfr_att_pairs.append({
                "sample": anchor,
                "same_unit_sample": pos_new,
            })
        else:
            cfr_att_pairs.append({
                "sample": anchor,
                "same_unit_sample": pos,
            })
        n_pos += 1

with open(os.path.join(save_dir, "CFR_att.json"), "w") as f:
    json.dump(cfr_att_pairs, f, indent=2, ensure_ascii=False)

# =====================================================
# CFR-Irr
# =====================================================
rng_irr = random.Random(args.seed + 3)
cfr_irr_pairs = []
rng_irr.shuffle(irr_samples)

for anchor in samples:
    n_pos = 0
    for pos in irr_samples:
        if n_pos >= max_compare:
            break
        if anchor["image_id"] == pos["image_id"]:
            continue
        att = pick_random_from_diff(anchor["atts"], pos["atts"], forget_att, rng=rng_irr)
        if att is None:
            continue
        composition = place_attribute(pos["obj"], att)
        pos_new = pos.copy()
        pos_new["caption"] = f"A photo of {composition}"
        pos_new["att"] = att
        cfr_irr_pairs.append({
            "sample": anchor,
            "same_unit_sample": pos_new,
        })
        n_pos += 1

with open(os.path.join(save_dir, "CFR_irr.json"), "w") as f:
    json.dump(cfr_irr_pairs, f, indent=2, ensure_ascii=False)

# =====================================================
# APR
# =====================================================
rng_apr = random.Random(args.seed + 4)
same_att_samples = rng_apr.sample(same_att_samples, min(n_samples, len(same_att_samples)))
apr_pairs = []
for so1 in same_att_samples:
    n_so2 = 0
    irr_tmp = irr_samples.copy()
    rng_apr.shuffle(irr_tmp)
    for so2 in irr_tmp:
        if n_so2 >= max_compare:
            break
        if so1["obj"] == so2["obj"]:
            random_att = pick_random_from_diff(so1["atts"], so2["atts"], so1["att"], rng=rng_apr)
            if random_att is None:
                continue
            composition = place_attribute(so2["obj"], random_att)
            so2_new = so2.copy()
            so2_new["att"] = random_att
            so2_new["caption"] = f"A photo of {composition}"
            apr_pairs.append({
                "sample": so1,
                "same_unit_sample": so2_new,
            })
            n_so2 += 1

with open(os.path.join(save_dir, "APR.json"), "w") as f:
    json.dump(apr_pairs, f, indent=2, ensure_ascii=False)

# =====================================================
# OPR
# =====================================================
rng_opr = random.Random(args.seed + 5)
same_obj_samples = rng_opr.sample(same_obj_samples, min(n_samples, len(same_obj_samples)))

opr_pairs = []
for sa1 in same_obj_samples:
    n_sa2 = 0
    irr_tmp = irr_samples.copy()
    rng_opr.shuffle(irr_tmp)
    for sa2 in irr_tmp:
        if n_sa2 >= max_compare:
            break
        if sa1["att"] in sa2["atts"] and not (
            forget_obj in conflict_obj.keys() and sa2["obj"] in conflict_obj[forget_obj]
        ):
            sa2_new = sa2.copy()
            sa2_new["att"] = sa1["att"]
            composition = place_attribute(sa2_new["obj"], sa2_new["att"])
            sa2_new["caption"] = f"A photo of {composition}"
            opr_pairs.append({
                "sample": sa1,
                "same_unit_sample": sa2_new,
            })
            n_sa2 += 1

with open(os.path.join(save_dir, "OPR.json"), "w") as f:
    json.dump(opr_pairs, f, indent=2, ensure_ascii=False)

# =====================================================
# IPR
# =====================================================
rng_ipr = random.Random(args.seed + 6)
irr_pairs = []
max_anchor = min(len(same_obj_samples), len(same_att_samples))
irr_tmp = irr_samples.copy()
rng_ipr.shuffle(irr_tmp)
max_anchor = min(max_anchor, len(irr_tmp))

for idx, si1 in enumerate(irr_tmp[:max_anchor]):
    si2_list = []
    trials = 0
    while len(si2_list) < max_compare and trials < 10 * max_compare:
        si2 = rng_ipr.choice(irr_tmp)
        trials += 1
        if si1["image_id"] == si2["image_id"]:
            continue

        si1_new, si2_new = si1.copy(), si2.copy()
        att_si1 = pick_random_from_diff(si2_new["atts"], si1_new["atts"], rng=rng_ipr)
        if att_si1 is None:
            continue
        si1_new["att"] = att_si1
        si1_new["caption"] = f"A photo of {place_attribute(si1_new['obj'], att_si1)}"

        att_si2 = pick_random_from_diff(si1_new["atts"], si2_new["atts"], att_si1, rng=rng_ipr)
        if att_si2 is None:
            continue
        si2_new["att"] = att_si2
        si2_new["caption"] = f"A photo of {place_attribute(si2_new['obj'], att_si2)}"

        si2_list.append({
            "sample": si1_new,
            "same_unit_sample": si2_new,
        })
    irr_pairs.extend(si2_list)

with open(os.path.join(save_dir, "IPR.json"), "w") as f:
    json.dump(irr_pairs, f, indent=2, ensure_ascii=False)

print(
    f"Built evaluation data for {forget_att} {forget_obj}: "
    f"{len(samples)} anchors, {len(irr_pairs)} IPR pairs in {save_dir}"
)
