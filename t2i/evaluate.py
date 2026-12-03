"""Milestone 3 metrics: FID, Inception Score, precision and recall, LPIPS diversity, object recall and paired
comparisons, on top of the CLIP score and KID in metrics.py.

FID, KID, IS and precision/recall all come from one pass of clean-fid's Inception network (the 2015
TensorFlow weights, clean resizing): the pool features for the distances and, through the same network's
classifier without its bias as in StyleGAN2-ADA, the class probabilities for IS.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cleanfid import fid as cfid
from cleanfid.inception_torchscript import InceptionV3W
from PIL import Image


class InceptionPass:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        cache = "./" if os.name == "nt" else "/tmp"
        self.net = InceptionV3W(cache, download=True, resize_inside=False).to(self.device).eval()
        self.weight = self.net.base.output.weight
        self.workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 1)

    @torch.no_grad()
    def _forward(self, x):
        feats = self.net(x)
        return torch.cat([feats, F.softmax(feats @ self.weight.T, dim=1)], 1)

    def files(self, files, cache=None):
        """Pool features [N,2048] and class probabilities [N,1008] in the order of files, cached as npz."""
        names = [Path(f).name for f in files]
        if cache is not None and Path(cache).exists():
            z = np.load(cache)
            if list(z["names"]) == names:
                return z["features"], z["probs"]
        out = cfid.get_files_features([str(f) for f in files], self._forward, num_workers=self.workers,
                                      batch_size=32, device=self.device, mode="clean", verbose=False)
        feats, probs = out[:, :2048], out[:, 2048:]
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, features=feats, probs=probs, names=np.array(names))
        return feats, probs


class FrechetReference:
    """FID against one fixed real set. The trace of sqrt(S_g S_r) is taken from the eigenvalues of the
    n x n Gram matrix of the centred generated features times S_r^(1/2), which equals the scipy sqrtm result
    and makes a bootstrap over the generated images cheap."""

    def __init__(self, real):
        real = real.astype(np.float64)
        self.mu = real.mean(0)
        sigma = np.cov(real, rowvar=False)
        w, v = np.linalg.eigh(sigma)
        self.root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        self.trace = float(np.trace(sigma))

    def __call__(self, gen, idx=None):
        g = gen.astype(np.float64) if idx is None else gen[idx].astype(np.float64)
        n = len(g)
        mu = g.mean(0)
        xc = g - mu
        m = xc @ self.root
        gram = m @ m.T if n <= m.shape[1] else m.T @ m
        tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh(gram / (n - 1)), 0, None)).sum()
        d = mu - self.mu
        return float(d @ d + (xc ** 2).sum() / (n - 1) + self.trace - 2 * tr_sqrt)

    def with_spread(self, gen, n_boot=200, seed=0):
        """FID and the standard deviation of its bootstrap over the generated images.

        Resampling with replacement repeats images and shifts FID upwards, so the spread is reported
        rather than a percentile interval; paired differences, where the shift cancels, use paired_delta."""
        rng = np.random.default_rng(seed)
        boots = [self(gen, rng.integers(0, len(gen), len(gen))) for _ in range(n_boot)]
        return self(gen), float(np.std(boots))


def inception_score(probs, splits=10):
    """IS as exp E[KL(p(y|x) || p(y))] over contiguous splits, mean and standard deviation."""
    scores = []
    for part in np.array_split(probs.astype(np.float64), splits):
        py = part.mean(0, keepdims=True)
        kl = (part * (np.log(part + 1e-12) - np.log(py + 1e-12))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


def _sq_dists(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return np.clip((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T, 0, None)


def precision_recall(gen, real, k=3):
    """Improved precision and recall (Kynkaanniemi et al. 2019): each set's manifold is the union of balls
    reaching its k-th nearest neighbour. Precision is the share of generated images inside the real manifold,
    recall the share of real images inside the generated one."""
    def radii(x):
        d = _sq_dists(x, x)
        return np.partition(d, k, axis=1)[:, k]
    r_real, r_gen = radii(real), radii(gen)
    d = _sq_dists(gen, real)
    precision = float((d <= r_real[None, :]).any(1).mean())
    recall = float((d.T <= r_gen[None, :]).any(1).mean())
    return precision, recall


def paired_delta(stat, a, b, n_boot=1000, seed=0):
    """stat(b) - stat(a) and a 95% interval from resampling the same prompt indices in both runs.
    a and b are aligned arrays (row i is prompt i in both); stat maps (array, idx) to a number."""
    n = len(a)
    rng = np.random.default_rng(seed)
    value = stat(b, np.arange(n)) - stat(a, np.arange(n))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(stat(b, idx) - stat(a, idx))
    return float(value), tuple(float(x) for x in np.percentile(boots, [2.5, 97.5]))


class LpipsDiversity:
    """Mean pairwise LPIPS (AlexNet) between the images of one prompt under different seeds."""

    def __init__(self, device="cuda"):
        import lpips
        self.device = device
        self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    def _load(self, f):
        x = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 127.5 - 1)
        return x.permute(2, 0, 1)[None].to(self.device)

    @torch.no_grad()
    def __call__(self, files):
        x = [self._load(f) for f in files]
        d = [self.net(x[i], x[j]).item() for i in range(len(x)) for j in range(i + 1, len(x))]
        return float(np.mean(d))


# words in a caption that name each COCO category; matched on word boundaries, lower case
COCO_WORDS = {
    "person": ["person", "persons", "people", "man", "men", "woman", "women", "boy", "boys", "girl", "girls",
               "child", "children", "kid", "kids", "player", "players", "guy", "guys", "lady", "ladies", "skier",
               "skiers", "surfer", "surfers", "skateboarder", "skateboarders", "snowboarder", "rider", "riders",
               "baby", "toddler", "adult", "adults", "crowd", "couple", "family", "batter", "catcher", "pitcher"],
    "bicycle": ["bicycle", "bicycles", "bike", "bikes"], "car": ["car", "cars"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "motorbikes"],
    "airplane": ["airplane", "airplanes", "plane", "planes", "jet", "jets", "aircraft", "airliner"],
    "bus": ["bus", "buses", "busses"], "train": ["train", "trains"], "truck": ["truck", "trucks"],
    "boat": ["boat", "boats", "ship", "ships", "sailboat", "sailboats", "kayak", "canoe"],
    "traffic light": ["traffic light", "traffic lights", "stop light", "stoplight"],
    "fire hydrant": ["fire hydrant", "hydrant"], "stop sign": ["stop sign", "stop signs"],
    "parking meter": ["parking meter", "parking meters", "meter", "meters"], "bench": ["bench", "benches"],
    "bird": ["bird", "birds", "duck", "ducks", "seagull", "seagulls", "pigeon", "pigeons", "goose", "geese", "parrot"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty"], "dog": ["dog", "dogs", "puppy", "puppies"],
    "horse": ["horse", "horses", "pony"], "sheep": ["sheep", "lamb", "lambs"],
    "cow": ["cow", "cows", "cattle", "bull", "calf"], "elephant": ["elephant", "elephants"],
    "bear": ["bear", "bears"], "zebra": ["zebra", "zebras"], "giraffe": ["giraffe", "giraffes"],
    "backpack": ["backpack", "backpacks"], "umbrella": ["umbrella", "umbrellas", "parasol"],
    "handbag": ["handbag", "handbags", "purse"], "tie": ["tie", "ties", "necktie"],
    "suitcase": ["suitcase", "suitcases", "luggage"], "frisbee": ["frisbee", "frisbees"], "skis": ["ski", "skis"],
    "snowboard": ["snowboard", "snowboards"],
    "sports ball": ["ball", "balls", "soccer ball", "tennis ball", "basketball", "volleyball"],
    "kite": ["kite", "kites"], "baseball bat": ["bat", "bats", "baseball bat"],
    "baseball glove": ["glove", "gloves", "mitt"], "skateboard": ["skateboard", "skateboards"],
    "surfboard": ["surfboard", "surfboards", "surf board"], "tennis racket": ["racket", "rackets", "racquet"],
    "bottle": ["bottle", "bottles"], "wine glass": ["wine glass", "wine glasses", "glass of wine"],
    "cup": ["cup", "cups", "mug", "mugs"], "fork": ["fork", "forks"], "knife": ["knife", "knives"],
    "spoon": ["spoon", "spoons"], "bowl": ["bowl", "bowls"], "banana": ["banana", "bananas"],
    "apple": ["apple", "apples"], "sandwich": ["sandwich", "sandwiches"], "orange": ["orange", "oranges"],
    "broccoli": ["broccoli"], "carrot": ["carrot", "carrots"], "hot dog": ["hot dog", "hot dogs", "hotdog", "hotdogs"],
    "pizza": ["pizza", "pizzas"], "donut": ["donut", "donuts", "doughnut", "doughnuts"],
    "cake": ["cake", "cakes", "cupcake", "cupcakes"], "chair": ["chair", "chairs"],
    "couch": ["couch", "couches", "sofa", "sofas"], "potted plant": ["plant", "plants", "potted plant"],
    "bed": ["bed", "beds"], "dining table": ["table", "tables"], "toilet": ["toilet", "toilets"],
    "tv": ["tv", "tvs", "television", "televisions"], "laptop": ["laptop", "laptops"], "mouse": ["mouse"],
    "remote": ["remote", "remotes", "controller", "controllers"], "keyboard": ["keyboard", "keyboards"],
    "cell phone": ["phone", "phones", "cell phone", "cellphone", "cellphones", "smartphone"],
    "microwave": ["microwave", "microwaves"], "oven": ["oven", "ovens", "stove"], "toaster": ["toaster"],
    "sink": ["sink", "sinks"], "refrigerator": ["refrigerator", "refrigerators", "fridge"],
    "book": ["book", "books"], "clock": ["clock", "clocks"], "vase": ["vase", "vases"], "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "teddy bears", "stuffed bear", "stuffed animal", "stuffed animals"],
    "hair drier": ["hair drier", "hair dryer", "blow dryer"], "toothbrush": ["toothbrush", "toothbrushes"],
}
_PATTERNS = {c: re.compile(r"\b(" + "|".join(re.escape(w) for w in ws) + r")\b") for c, ws in COCO_WORDS.items()}
_PATTERNS["bear"] = re.compile(r"(?<!teddy )(?<!stuffed )\b(bear|bears)\b")


def prompt_objects(prompt, image_objects):
    """The COCO categories that are annotated in the source photo and named in its caption."""
    text = prompt.lower()
    return sorted(c for c in image_objects if c in _PATTERNS and _PATTERNS[c].search(text))


class ObjectDetector:
    """torchvision Faster R-CNN ResNet-50 FPN v2 trained on COCO (box mAP 46.7 on val2017)."""

    def __init__(self, device="cuda", threshold=0.5):
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
        self.names = weights.meta["categories"]
        self.device, self.threshold = device, threshold

    @torch.no_grad()
    def __call__(self, files, batch_size=8):
        """For each image the set of category names detected above the score threshold."""
        out = []
        for i in range(0, len(files), batch_size):
            x = [torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
                 .to(self.device) for f in files[i:i + batch_size]]
            for det in self.model(x):
                keep = det["scores"] >= self.threshold
                out.append(sorted({self.names[j] for j in det["labels"][keep].tolist()}))
        return out


def object_recall(targets, detected):
    """Per prompt the share of its named objects that the detector finds; None when the caption names none."""
    return [len(set(t) & set(d)) / len(t) if t else None for t, d in zip(targets, detected)]


def prompt_types(prompt):
    """Flags for prompt properties that text-to-image models are known to find hard."""
    t = prompt.lower()
    return {
        "counting": bool(re.search(r"\b(two|three|four|five|six|seven|eight|nine|ten|several|pair of|\d+)\b", t)),
        "spatial": bool(re.search(r"\b(on top of|next to|beside|behind|under|underneath|in front of|left|right|"
                                  r"above|below|between|near|across from|inside|outside)\b", t)),
        "colour": bool(re.search(r"\b(red|blue|green|yellow|white|black|brown|orange|pink|purple|gray|grey)\b", t)),
        "text": bool(re.search(r"\b(sign|signs|reads|says|written|words?|letters?|text|logo)\b", t)),
    }


def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default
