#!/usr/bin/env python3
"""O1: object-list canonicalization + over-prediction filter (inference-only)."""
from __future__ import annotations

import re
from typing import Iterable

# COCO-oriented synonym / near-dup collapse (pred token → canonical)
OBJECT_SYNONYM_MAP: dict[str, str] = {
    'man': 'person',
    'woman': 'person',
    'boy': 'person',
    'girl': 'person',
    'people': 'person',
    'human': 'person',
    'child': 'person',
    'kid': 'person',
    'men': 'person',
    'women': 'person',
    'bike': 'bicycle',
    'bicycle': 'bicycle',
    'motorbike': 'motorcycle',
    'motorcycle': 'motorcycle',
    'puppy': 'dog',
    'doggy': 'dog',
    'kitty': 'cat',
    'kitten': 'cat',
    'automobile': 'car',
    'auto': 'car',
    'taxi': 'car',
    'cab': 'car',
    'suv': 'car',
    'van': 'truck',  # coarse; COCO has separate truck
    'lorry': 'truck',
    'airplane': 'aeroplane',
    'plane': 'aeroplane',
    'aeroplane': 'aeroplane',
    'tv': 'tv',
    'television': 'tv',
    'monitor': 'tv',
    'couch': 'couch',
    'sofa': 'couch',
    'cellphone': 'cell phone',
    'mobile phone': 'cell phone',
    'phone': 'cell phone',
    'smartphone': 'cell phone',
    'aeroplane': 'airplane',
    'aeroplanes': 'airplane',
    'planes': 'airplane',
    'airplanes': 'airplane',
    'traffic light': 'traffic light',
    'stoplight': 'traffic light',
    'stop light': 'traffic light',
    'plant': 'potted plant',
    'potted plant': 'potted plant',
    'flower': 'potted plant',
    'table': 'dining table',
    'diningtable': 'dining table',
    'dining table': 'dining table',
    'fridge': 'refrigerator',
    'refrigerator': 'refrigerator',
    'remote control': 'remote',
    'mouse': 'mouse',
    'computer mouse': 'mouse',
    'laptop computer': 'laptop',
    'notebook': 'laptop',
    'handbag': 'handbag',
    'purse': 'handbag',
    'backpack': 'backpack',
    'rucksack': 'backpack',
    'umbrella': 'umbrella',
    'wine glass': 'wine glass',
    'wineglass': 'wine glass',
    'glass': 'wine glass',  # risky; keep only if alone — handled below
    'boat': 'boat',
    'ship': 'boat',
    'train': 'train',
    'locomotive': 'train',
    'bus': 'bus',
    'coach': 'bus',
    'skateboard': 'skateboard',
    'surfboard': 'surfboard',
    'skis': 'skis',
    'ski': 'skis',
    'snowboard': 'snowboard',
    'baseball bat': 'baseball bat',
    'baseball glove': 'baseball glove',
    'sports ball': 'sports ball',
    'ball': 'sports ball',
    'tennis racket': 'tennis racket',
    'racket': 'tennis racket',
    'kite': 'kite',
    'bottle': 'bottle',
    'cup': 'cup',
    'bowl': 'bowl',
    'banana': 'banana',
    'apple': 'apple',
    'orange': 'orange',
    'broccoli': 'broccoli',
    'carrot': 'carrot',
    'hot dog': 'hot dog',
    'hotdog': 'hot dog',
    'pizza': 'pizza',
    'donut': 'donut',
    'doughnut': 'donut',
    'cake': 'cake',
    'chair': 'chair',
    'bench': 'bench',
    'bed': 'bed',
    'toilet': 'toilet',
    'sink': 'sink',
    'microwave': 'microwave',
    'oven': 'oven',
    'toaster': 'toaster',
    'clock': 'clock',
    'vase': 'vase',
    'scissors': 'scissors',
    'teddy bear': 'teddy bear',
    'teddy': 'teddy bear',
    'hair drier': 'hair drier',
    'hair dryer': 'hair drier',
    'toothbrush': 'toothbrush',
    'book': 'book',
    'books': 'book',
    'knife': 'knife',
    'fork': 'fork',
    'spoon': 'spoon',
    'bird': 'bird',
    'cat': 'cat',
    'dog': 'dog',
    'horse': 'horse',
    'sheep': 'sheep',
    'cow': 'cow',
    'elephant': 'elephant',
    'bear': 'bear',
    'zebra': 'zebra',
    'giraffe': 'giraffe',
    'backpack': 'backpack',
    'umbrella': 'umbrella',
    'tie': 'tie',
    'suitcase': 'suitcase',
    'frisbee': 'frisbee',
    'skis': 'skis',
    'snowboard': 'snowboard',
    'kite': 'kite',
    'baseball bat': 'baseball bat',
    'baseball glove': 'baseball glove',
    'skateboard': 'skateboard',
    'surfboard': 'surfboard',
    'tennis racket': 'tennis racket',
    'bottle': 'bottle',
    'wine glass': 'wine glass',
    'cup': 'cup',
    'fork': 'fork',
    'knife': 'knife',
    'spoon': 'spoon',
    'bowl': 'bowl',
    'banana': 'banana',
    'apple': 'apple',
    'sandwich': 'sandwich',
    'orange': 'orange',
    'broccoli': 'broccoli',
    'carrot': 'carrot',
    'hot dog': 'hot dog',
    'pizza': 'pizza',
    'donut': 'donut',
    'cake': 'cake',
    'chair': 'chair',
    'couch': 'couch',
    'potted plant': 'potted plant',
    'bed': 'bed',
    'dining table': 'dining table',
    'toilet': 'toilet',
    'tv': 'tv',
    'laptop': 'laptop',
    'mouse': 'mouse',
    'remote': 'remote',
    'keyboard': 'keyboard',
    'cell phone': 'cell phone',
    'microwave': 'microwave',
    'oven': 'oven',
    'toaster': 'toaster',
    'sink': 'sink',
    'refrigerator': 'refrigerator',
    'book': 'book',
    'clock': 'clock',
    'vase': 'vase',
    'scissors': 'scissors',
    'teddy bear': 'teddy bear',
    'hair drier': 'hair drier',
    'toothbrush': 'toothbrush',
    'fire hydrant': 'fire hydrant',
    'hydrant': 'fire hydrant',
    'stop sign': 'stop sign',
    'parking meter': 'parking meter',
    'bench': 'bench',
    'bird': 'bird',
    'cat': 'cat',
    'dog': 'dog',
    'horse': 'horse',
    'sheep': 'sheep',
    'cow': 'cow',
    'elephant': 'elephant',
    'bear': 'bear',
    'zebra': 'zebra',
    'giraffe': 'giraffe',
    'hat': 'hat',  # not coco — will drop if allowlist on
    'road': 'road',
    'street': 'street',
    'sky': 'sky',
    'water': 'water',
    'tree': 'tree',
    'grass': 'grass',
    'building': 'building',
    'wall': 'wall',
    'floor': 'floor',
    'ground': 'ground',
    'food': 'food',
    'meal': 'meal',
    'dish': 'dish',
}

# Tokens that are attributes/scene fluff — drop from object lists
DROP_NON_OBJECTS = {
    'red', 'blue', 'green', 'yellow', 'black', 'white', 'brown', 'gray', 'grey',
    'orange', 'pink', 'purple', 'large', 'small', 'big', 'tiny', 'old', 'new',
    'blurry', 'photo', 'image', 'picture', 'scene', 'background', 'foreground',
    'outdoor', 'indoor', 'outside', 'inside', 'day', 'night', 'sunny', 'cloudy',
    'beautiful', 'several', 'many', 'some', 'various', 'other', 'others',
    'left', 'right', 'top', 'bottom', 'near', 'far', 'close', 'view',
    'sitting', 'standing', 'lying', 'walking', 'running', 'riding', 'holding',
    'playing', 'looking', 'wearing', 'using',
}

# Optional COCO-80 allowlist (canonical names as used in gold trusted_objects)
COCO_ALLOW = {
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
}

# Normalize aeroplane↔airplane for matching gold which may use either
ALIASES_FOR_MATCH = {
    'aeroplane': 'airplane',
    'airplane': 'airplane',
}


def _norm_token(t: str) -> str:
    t = t.lower().strip()
    t = re.sub(r'[^a-z0-9 \-]', '', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def canonicalize_token(tok: str) -> str | None:
    t = _norm_token(tok)
    if not t or t in DROP_NON_OBJECTS:
        return None
    # strip leading articles
    for art in ('a ', 'an ', 'the '):
        if t.startswith(art):
            t = t[len(art):]
    if t in DROP_NON_OBJECTS:
        return None
    # avoid mapping bare "glass" → wine glass (too aggressive)
    if t == 'glass':
        return None
    if t in OBJECT_SYNONYM_MAP:
        t = OBJECT_SYNONYM_MAP[t]
    t = ALIASES_FOR_MATCH.get(t, t)
    return t or None


def canonicalize_list(tokens: Iterable[str], *, coco_only: bool = True) -> list[str]:
    out: list[str] = []
    seen = set()
    for raw in tokens:
        c = canonicalize_token(raw)
        if c is None:
            continue
        if coco_only and c not in COCO_ALLOW:
            continue
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


def filter_by_max_k(tokens: list[str], max_k: int | None) -> list[str]:
    if max_k is None or max_k <= 0:
        return tokens
    return tokens[:max_k]


def apply_o1(
    raw_tokens: list[str],
    *,
    coco_only: bool = True,
    max_k: int | None = 3,  # Method v1.0 frozen
) -> list[str]:
    """Candidate → canonicalize → optional top-K keep (order-preserving)."""
    cans = canonicalize_list(raw_tokens, coco_only=coco_only)
    return filter_by_max_k(cans, max_k)
