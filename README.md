# From Words to Worlds: Text-to-Image Generation with CLIP and Stable Diffusion

IE 7615 Deep Learning for AI, generative project. Group 9: Aaditya Krishna, Pratham Shah, Sanjana Menon.

We condition a pre-trained latent diffusion model, Stable Diffusion v1.5, on Transformer text embeddings and study how the text representation, the sampler, the number of steps and the guidance strength shape the generated images. The text encoder, UNet and VAE are loaded separately and driven by our own classifier-free guidance loop instead of the packaged pipeline, so the conditioning tensor can come from any encoder and every sampling choice is explicit.

## Repository layout

| Path | Contents |
|---|---|
| `t2i/config.py` | model ids, seed, split sizes and filter thresholds |
| `t2i/coco.py` | COCO index, balanced sampling, image download and preprocessing, CLIP caption filter |
| `t2i/captions.py` | caption cleaning rules |
| `t2i/text.py` | CLIP text encoder from the Stable Diffusion checkpoint, BERT encoder, eval embedding cache |
| `t2i/alignment.py` | CLIP image and text features in the shared space, recall@K |
| `t2i/diffusion.py` | UNet and VAE with our guidance loop and six schedulers |
| `scripts/` | command line versions of the notebook steps |
| `notebooks/01_coco_subset.ipynb` | builds and inspects the curated dataset |
| `notebooks/02_text_to_embedding.ipynb` | text to embedding pipeline, embedding analysis, five prompt to image test runs |
| `prompts/` | prompts written by the team |
| `docs/` | milestone documents |

## Running on Google Colab

Open a notebook in Colab, select a GPU runtime (a T4 is enough) and run all cells.

[01_coco_subset](https://colab.research.google.com/github/pratham093/IE7615-Generative-Project/blob/main/notebooks/01_coco_subset.ipynb) runs first, then [02_text_to_embedding](https://colab.research.google.com/github/pratham093/IE7615-Generative-Project/blob/main/notebooks/02_text_to_embedding.ipynb).

The first cell mounts Google Drive, clones this repository and installs `requirements.txt`. Outputs go to `MyDrive/IE7615_Generative/`:

| Drive path | Contents | Written by |
|---|---|---|
| `coco_cache/` | COCO 2017 annotation archive and a compact index per split | 01 |
| `coco_t2i.zip` | the curated dataset | 01 |
| `embeddings/eval_text.pt` | conditioning for the 1,000 eval prompts | 02 |
| `results/m1/` | figures, metadata copies, test samples and their settings | 01, 02 |

Notebook 01 downloads about 1 GB of COCO images; everything after that is read from Drive.

## Running locally

A CUDA GPU with at least 8 GB is recommended. Install PyTorch for your platform from pytorch.org, then:

```bash
pip install -r requirements.txt
python scripts/prepare_coco.py --out work/coco_t2i --cache work/coco_cache
python scripts/encode_text.py --data work/coco_t2i --out work/embeddings/eval_text.pt
python scripts/generate.py --prompts prompts/m1_custom.txt --out results/samples --scheduler ddim --steps 50 --guidance 7.5
```

## Data

The subset comes from COCO Captions 2017: 4,000 images from train2017 for fine-tuning and 1,000 from val2017 for evaluation. Images are balanced across the 12 COCO supercategories by the supercategory that covers the most area, grayscale images and images under 320 px or wider than 2:1 are removed, and the rest are center cropped to 512 x 512. Captions are normalised, limited to 5 to 40 words and 77 CLIP tokens, deduplicated per image, and the 2% that agree least with their image under CLIP ViT-L/14 are dropped. Each image keeps at least 3 captions, and one of them is its primary prompt.

| File | Contents |
|---|---|
| `images/{train,eval}/<12 digit COCO id>.jpg` | 512 x 512 RGB crops |
| `metadata.jsonl` | one line per image: split, file, COCO id and url, original size, dominant supercategory, object names, primary caption, kept captions with CLIP scores, raw captions, dropped captions with the reason |
| `pairs.csv` | one row per kept caption: image id, split, file, caption, CLIP score, primary flag |
| `stats.json` | counts after every filter, supercategory counts before and after balancing, CLIP threshold |

The images themselves are not stored in this repository. The code rebuilds the same subset from the COCO servers.

## Models

| Role | Model | Hugging Face id |
|---|---|---|
| Denoiser and autoencoder | Stable Diffusion v1.5 UNet (860M) and VAE | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Text encoder | CLIP ViT-L/14 text transformer (123M), as stored in the checkpoint | same |
| Caption filter and retrieval | CLIP ViT-L/14 image and text towers | `openai/clip-vit-large-patch14` |
| Alternative text encoder | BERT base uncased (110M) | `bert-base-uncased` |

## Reproducibility

Library versions are pinned in `requirements.txt`. The subset sampling, the primary caption choice and every generation use seed 42 (generation uses 42 plus the prompt index). Initial noise is drawn with a CPU generator, so a seed gives the same starting latent on any GPU. Notebook 02 checks our sampling loop against `diffusers.StableDiffusionPipeline` built from the same modules and reports the largest pixel difference.

## Licenses

Stable Diffusion v1.5 is released under the CreativeML OpenRAIL-M license, which restricts harmful uses. COCO annotations are CC BY 4.0, and the images remain under their original Flickr licenses.
