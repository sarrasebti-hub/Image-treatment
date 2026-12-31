"""Hallucination evaluation for MS-COCO image captioning (PDF Sec. 10.4 & 11.3).

Computes three hallucination rates:
1. Object hallucination (CHAIR_s, CHAIR_i) against COCO GT instances_*.json
2. Attribute hallucination (color/size/material claims unsupported by GT captions)
3. Relation hallucination (spatial/action predicates unsupported by GT captions)
"""

import json
import re
from collections import defaultdict
from pathlib import Path

# Standard MS-COCO 80-class synonym mapping for CHAIR evaluation
COCO_SYNONYMS = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "boys", "girl", "girls", "child", "children", "kid", "kids", "player", "skier", "surfer", "rider", "pedestrian", "lady", "guy"],
    "bicycle": ["bicycle", "bicycles", "bike", "bikes"],
    "car": ["car", "cars", "automobile", "sedan", "vehicle", "suv", "taxi", "cab"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "scooter"],
    "airplane": ["airplane", "airplanes", "plane", "planes", "jet", "aircraft"],
    "bus": ["bus", "buses"],
    "train": ["train", "trains", "locomotive", "subway"],
    "truck": ["truck", "trucks", "pickup", "lorry"],
    "boat": ["boat", "boats", "ship", "ships", "yacht", "canoe", "kayak", "ferry"],
    "traffic light": ["traffic light", "traffic lights", "stoplight"],
    "fire hydrant": ["fire hydrant", "fire hydrants", "hydrant"],
    "stop sign": ["stop sign", "stop signs"],
    "parking meter": ["parking meter", "parking meters"],
    "bench": ["bench", "benches"],
    "bird": ["bird", "birds", "pigeon", "seagull", "duck", "owl", "eagle", "swan", "crow", "parrot"],
    "cat": ["cat", "cats", "kitten", "kittens"],
    "dog": ["dog", "dogs", "puppy", "puppies"],
    "horse": ["horse", "horses", "pony", "ponies"],
    "sheep": ["sheep", "lamb", "lambs"],
    "cow": ["cow", "cows", "cattle", "bull", "calf"],
    "elephant": ["elephant", "elephants"],
    "bear": ["bear", "bears", "cub"],
    "zebra": ["zebra", "zebras"],
    "giraffe": ["giraffe", "giraffes"],
    "backpack": ["backpack", "backpacks", "rucksack"],
    "umbrella": ["umbrella", "umbrellas", "parasol"],
    "handbag": ["handbag", "handbags", "purse", "bag"],
    "tie": ["tie", "ties", "necktie"],
    "suitcase": ["suitcase", "suitcases", "luggage", "baggage"],
    "frisbee": ["frisbee", "frisbees"],
    "skis": ["ski", "skis"],
    "snowboard": ["snowboard", "snowboards"],
    "sports ball": ["ball", "balls", "soccer ball", "baseball", "tennis ball", "basketball", "football"],
    "kite": ["kite", "kites"],
    "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "mitt", "glove"],
    "skateboard": ["skateboard", "skateboards"],
    "surfboard": ["surfboard", "surfboards"],
    "tennis racket": ["tennis racket", "racket", "racquet"],
    "bottle": ["bottle", "bottles"],
    "wine glass": ["wine glass", "wine glasses", "goblet"],
    "cup": ["cup", "cups", "mug", "mugs"],
    "fork": ["fork", "forks"],
    "knife": ["knife", "knives"],
    "spoon": ["spoon", "spoons"],
    "bowl": ["bowl", "bowls"],
    "banana": ["banana", "bananas"],
    "apple": ["apple", "apples"],
    "sandwich": ["sandwich", "sandwiches", "burger", "hotdog"],
    "orange": ["orange", "oranges"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot", "carrots"],
    "hot dog": ["hot dog", "hotdog", "hot dogs"],
    "pizza": ["pizza", "pizzas"],
    "donut": ["donut", "donuts", "doughnut", "doughnuts"],
    "cake": ["cake", "cakes", "cupcake"],
    "chair": ["chair", "chairs", "armchair", "stool"],
    "couch": ["couch", "couches", "sofa", "sofas"],
    "potted plant": ["potted plant", "plant", "plants", "houseplant"],
    "bed": ["bed", "beds"],
    "dining table": ["dining table", "table", "tables", "desk"],
    "toilet": ["toilet", "toilets"],
    "tv": ["tv", "television", "monitor", "screen"],
    "laptop": ["laptop", "laptops", "computer"],
    "mouse": ["mouse"],
    "remote": ["remote", "remote control"],
    "keyboard": ["keyboard", "keyboards"],
    "cell phone": ["cell phone", "phone", "smartphone", "mobile"],
    "microwave": ["microwave"],
    "oven": ["oven", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink", "sinks"],
    "refrigerator": ["refrigerator", "fridge"],
    "book": ["book", "books"],
    "clock": ["clock", "clocks"],
    "vase": ["vase", "vases"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "teddy"],
    "hair drier": ["hair drier", "hair dryer"],
    "toothbrush": ["toothbrush", "toothbrushes"],
}

SYNONYM_TO_COCO = {}
for coco_cls, syns in COCO_SYNONYMS.items():
    for s in syns:
        SYNONYM_TO_COCO[s] = coco_cls

MULTI_WORD_SYNS = sorted([s for s in SYNONYM_TO_COCO if " " in s], key=len, reverse=True)
SINGLE_WORD_SYNS = {s for s in SYNONYM_TO_COCO if " " not in s}

ATTRIBUTES = {
    "red", "blue", "green", "yellow", "black", "white", "brown", "gray", "grey",
    "orange", "pink", "purple", "silver", "gold", "wooden", "metal", "plastic",
    "glass", "large", "small", "big", "tiny", "tall", "short", "long", "young", "old",
}
RELATIONS = {
    "on", "in", "under", "behind", "beside", "near", "next", "above", "below",
    "holding", "riding", "sitting", "standing", "walking", "running", "eating",
    "playing", "wearing", "carrying", "looking", "flying", "jumping", "parked",
}


def load_gt_coco_objects(instances_paths: list[Path]) -> dict[int, set[str]]:
    """Map image_id -> set of ground-truth COCO category names."""
    gt = defaultdict(set)
    for path in instances_paths:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cat_map = {c["id"]: c["name"] for c in data["categories"]}
        for ann in data["annotations"]:
            gt[int(ann["image_id"])].add(cat_map[ann["category_id"]])
    return gt


def extract_coco_objects_from_caption(caption: str) -> list[str]:
    text = caption.lower()
    found = []
    for mw in MULTI_WORD_SYNS:
        if re.search(rf"\b{re.escape(mw)}\b", text):
            found.append(SYNONYM_TO_COCO[mw])
            text = re.sub(rf"\b{re.escape(mw)}\b", " ", text)
    for tok in re.findall(r"\b[a-z]+\b", text):
        if tok in SINGLE_WORD_SYNS:
            found.append(SYNONYM_TO_COCO[tok])
    return found


def evaluate_hallucinations(predictions: dict, gt_objects: dict[int, set[str]]) -> dict:
    """Compute CHAIR_s, CHAIR_i, attribute, and relation hallucination rates."""
    total_imgs = 0
    chair_s_hits = 0
    total_mentioned_objs = 0
    hallucinated_objs = 0

    attr_imgs = 0
    attr_halluc_imgs = 0
    rel_imgs = 0
    rel_halluc_imgs = 0
    per_image = {}

    for img_id_str, item in predictions.items():
        img_id = int(img_id_str)
        cap = item.get("generated_caption", "").strip()
        refs = item.get("references", [])
        if not cap:
            continue

        total_imgs += 1
        gt_set = set(gt_objects.get(img_id, set()))
        # Also include COCO objects explicitly named in reference captions to avoid false positives
        for r in refs:
            gt_set.update(extract_coco_objects_from_caption(r))

        mentioned = extract_coco_objects_from_caption(cap)
        total_mentioned_objs += len(mentioned)
        halluc = [m for m in mentioned if m not in gt_set]
        hallucinated_objs += len(halluc)
        if halluc:
            chair_s_hits += 1

        ref_tokens = set()
        for r in refs:
            ref_tokens.update(re.findall(r"\b[a-z]+\b", r.lower()))
        cap_tokens = set(re.findall(r"\b[a-z]+\b", cap.lower()))

        cap_attrs = cap_tokens & ATTRIBUTES
        if cap_attrs:
            attr_imgs += 1
            if not cap_attrs.issubset(ref_tokens):
                attr_halluc_imgs += 1

        cap_rels = cap_tokens & RELATIONS
        if cap_rels:
            rel_imgs += 1
            if not cap_rels.issubset(ref_tokens):
                rel_halluc_imgs += 1

        per_image[img_id_str] = {
            "hallucinated_objects": list(dict.fromkeys(halluc)),
            "object_hallucination": bool(halluc),
        }

    return {
        "images_evaluated": total_imgs,
        "CHAIR_s": round(chair_s_hits / total_imgs, 4) if total_imgs else 0.0,
        "CHAIR_i": round(hallucinated_objs / total_mentioned_objs, 4) if total_mentioned_objs else 0.0,
        "attribute_hallucination_rate": round(attr_halluc_imgs / total_imgs, 4) if total_imgs else 0.0,
        "relation_hallucination_rate": round(rel_halluc_imgs / total_imgs, 4) if total_imgs else 0.0,
        "total_mentioned_objects": total_mentioned_objs,
        "hallucinated_objects_count": hallucinated_objs,
        "per_image": per_image,
    }
