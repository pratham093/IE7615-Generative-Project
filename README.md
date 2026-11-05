# From Words to Worlds: Text-to-Image Generation with CLIP and Stable Diffusion

IE 7615 Deep Learning for AI, generative project. Group 9: Aaditya Krishna, Pratham Shah, Sanjana Menon.

We condition a pre-trained latent diffusion model, Stable Diffusion v1.5, on Transformer text embeddings and study how the text representation, the sampler, the noise schedule and the guidance strategy shape the generated images. The text encoder, UNet and VAE are loaded separately and driven by our own classifier-free guidance loop instead of the packaged pipeline, so the conditioning tensor can come from any encoder and every sampling choice is explicit.

## Repository layout

| Path | Contents |
|---|---|
| `t2i/config.py` | model ids, seed, split sizes and filter thresholds |
| `t2i/coco.py` | COCO index, balanced sampling, image download and preprocessing, CLIP caption filter |
| `t2i/captions.py` | caption cleaning rules |
| `t2i/text.py` | CLIP text encoder from the Stable Diffusion checkpoint, BERT encoder, eval embedding cache |
| `t2i/latents.py` | pixel normalisation, VAE latent cache, reconstruction quality |
| `t2i/alignment.py` | CLIP image and text features in the shared space, recall@K |
| `t2i/diffusion.py` | UNet and VAE with our guidance loop and six schedulers |
| `notebooks/01_coco_subset.ipynb` | builds and inspects the curated dataset and its latents |
| `notebooks/02_text_to_embedding.ipynb` | text to embedding pipeline, embedding analysis, five prompt to image test runs |
| `scripts/` | command line versions of the notebook steps |
| `slurm/` | environment setup and job script for the Explorer cluster |
| `run_m1.bat`, `run_m1.sh` | one-step Milestone 1 run on a laptop GPU, guide in `RUN_ON_A_LAPTOP.md` |
| `prompts/` | prompts written by the team |
| `docs/` | milestone documents |

## Where to run

Everything needs a CUDA GPU. The batch sizes are chosen to fit an 8 GB card. Run notebook 01 before notebook 02.

### Northeastern Explorer cluster

Home directories have a 75 GB quota, so the environment, model cache and outputs live on `/scratch/$USER/ie7615`. Scratch is not backed up and old files are purged, so final results are copied back into the repository.

```bash
mkdir -p /scratch/$USER/ie7615 && cd /scratch/$USER/ie7615
git clone https://github.com/pratham093/IE7615-Generative-Project.git
cd IE7615-Generative-Project

# once: build the environment inside a short interactive job
srun --partition=short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash
bash slurm/setup_env.sh
exit

# run both notebooks, the second after the first has finished
jid=$(sbatch --parsable slurm/run_notebook.sbatch notebooks/01_coco_subset.ipynb)
sbatch --dependency=afterok:$jid slurm/run_notebook.sbatch notebooks/02_text_to_embedding.ipynb
squeue -u $USER
```

Each job gets one GPU on the `gpu` partition for up to 8 hours, saves `<notebook>_executed.ipynb` next to the notebook, logs to `slurm-ie7615-nb-<job id>.out`, and writes its outputs to `work/` inside the clone. The notebooks also run interactively in JupyterLab through Open OnDemand (partition `gpu-interactive`, 2 hours) with the kernel "IE7615 (scratch env)".

### A local GPU (Windows or Linux)

```bash
python -m venv .venv
.venv\Scripts\activate                # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt jupyterlab
jupyter lab notebooks
```

Outputs, the dataset and the Hugging Face model cache go to `work/` in the repository, about 7 GB together. Set the environment variable `T2I_STORE` to put them somewhere else. `run_m1.bat` (Windows) and `run_m1.sh` (Linux) do all of the above, run both notebooks headless and pack `M1_results.zip` with `scripts/pack_results.py`.

### Google Colab

Open [01_coco_subset](https://colab.research.google.com/github/pratham093/IE7615-Generative-Project/blob/main/notebooks/01_coco_subset.ipynb) and then [02_text_to_embedding](https://colab.research.google.com/github/pratham093/IE7615-Generative-Project/blob/main/notebooks/02_text_to_embedding.ipynb) on a GPU runtime. The first cell mounts Google Drive, clones this repository and installs `requirements.txt`, and outputs go to `MyDrive/IE7615_Generative/`.

### Outputs

| Path in the output folder | Contents | Written by |
|---|---|---|
| `coco_cache/` | COCO 2017 annotation archive and a compact index per split | 01 |
| `coco_t2i/`, `coco_t2i.zip` | the curated dataset, as a folder and as one archive | 01 |
| `latents/{train,eval}_latents.pt` | VAE posterior mean and std of every image | 01 |
| `embeddings/eval_text.pt` | conditioning for the 1,000 eval prompts | 02 |
| `results/m1/` | figures, metadata copies, test samples and their settings | 01, 02 |
| `hf/` | Hugging Face model cache (outside Colab) | 01, 02 |

### Command line

```bash
python scripts/prepare_coco.py --out work/coco_t2i --cache work/coco_cache
python scripts/encode_latents.py --data work/coco_t2i --out work/latents
python scripts/encode_text.py --data work/coco_t2i --out work/embeddings/eval_text.pt
python scripts/generate.py --prompts prompts/m1_custom.txt --out results/samples --scheduler ddim --steps 50 --guidance 7.5
```

## Data

The subset comes from COCO Captions 2017: 4,000 images from train2017 for fine-tuning and 1,000 from val2017 for evaluation. Images are balanced across the 12 COCO supercategories by the supercategory that covers the most area, grayscale images and images under 320 px or wider than 2:1 are removed, and the rest are center cropped to 512 x 512. For the diffusion model the pixels are scaled to [-1, 1] and encoded once by the Stable Diffusion VAE into 4 x 64 x 64 latents. Captions are normalised, limited to 5 to 40 words and 77 CLIP tokens, deduplicated per image, and the 2% that agree least with their image under CLIP ViT-L/14 are dropped. Each image keeps at least 3 captions, and one of them is its primary prompt.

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

Library versions are pinned in `requirements.txt`, and PyTorch 2.14.1 with CUDA 12.6 is used on the cluster and on local GPUs. The subset sampling, the primary caption choice and every generation use seed 42 (generation uses 42 plus the prompt index). Initial noise is drawn with a CPU generator, so a seed gives the same starting latent on any GPU. Notebook 02 checks our sampling loop against `diffusers.StableDiffusionPipeline` built from the same modules and reports the largest pixel difference.

## Licenses

Stable Diffusion v1.5 is released under the CreativeML OpenRAIL-M license, which restricts harmful uses. COCO annotations are CC BY 4.0, and the images remain under their original Flickr licenses.
