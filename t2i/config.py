SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP_MODEL = "openai/clip-vit-large-patch14"
BERT_MODEL = "bert-base-uncased"
# caption filter: a CLIP that neither conditions nor evaluates, applied to the train split only
CLIP_FILTER_MODEL = "openai/clip-vit-base-patch32"
EVAL_CLIP = ("ViT-H-14", "laion2b_s32b_b79k")

SEED = 42
IMAGE_SIZE = 512
MAX_TOKENS = 77

# our split name -> (COCO 2017 split, number of images)
SPLITS = {"train": ("train2017", 4000), "eval": ("val2017", 1000)}

COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

MIN_SIDE = 320
MAX_ASPECT = 2.0
MIN_WORDS = 5
MAX_WORDS = 40
MIN_CAPTIONS = 3
CLIP_DROP_PERCENT = 2.0
CANDIDATE_SPARE = 1.25
