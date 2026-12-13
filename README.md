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
| `t2i/diffusion.py` | UNet and VAE with our guidance loop: six schedulers, timestep spacing, Karras sigmas, conditioning strength, per-prompt seeds |
| `t2i/validate.py` | fp32 check of our loop against `diffusers.StableDiffusionPipeline` |
| `t2i/adapter.py` | the 2-layer Transformer adapter used for BERT and for the CLIP control |
| `t2i/conditioning.py` | prompts to the 77 x 768 conditioning for each embedding choice, LoRA loading |
| `t2i/train.py` | training of the BERT adapter, CLIP adapter and LoRA, with resumable checkpoints and logs |
| `t2i/runs.py` | run configs (one factor changed from the baseline) and the resumable image generator |
| `t2i/prompts.py` | eval and stratified 250-prompt sets with stored per-prompt seeds |
| `t2i/safety.py` | the Stable Diffusion safety checker applied to every generated image |
| `t2i/metrics.py` | OpenCLIP ViT-H/14 CLIP score and KID on clean-fid Inception features, with bootstrap intervals |
| `t2i/evaluate.py` | FID, Inception Score, precision and recall, LPIPS diversity, object recall, paired bootstrap |
| `t2i/demo.py` | the live demo: five settings from one seed, a guidance sweep and free settings, with every request logged |
| `configs/m2/`, `configs/m3/` | one JSON file per run |
| `notebooks/01_coco_subset.ipynb` | builds and inspects the curated dataset and its latents |
| `notebooks/02_text_to_embedding.ipynb` | text to embedding pipeline, embedding analysis, five prompt to image test runs |
| `notebooks/03_m2_loop_and_sweeps.ipynb` | loop validation and the sampler, schedule, guidance, strength and embedding runs |
| `notebooks/04_m2_adapters_and_lora.ipynb` | training of the three variants, training logs, their generation runs |
| `notebooks/05_m2_tuning_summary.ipynb` | scores, tuning figures, picks for the 1,000-prompt anchors, early samples |
| `notebooks/06_m3_generation.ipynb` | Milestone 3 generation: anchors, guidance by embedding, diversity seeds, novel prompts, matched loop check |
| `notebooks/07_m3_evaluation.ipynb` | FID, IS, KID, precision and recall, CLIP score, object recall, LPIPS, paired comparisons, tables, figures, galleries |
| `notebooks/08_m4_live_demo.ipynb` | Milestone 4 live demo in Gradio, with a public link and a fallback cell |
| `notebooks/09_m4_long_training.ipynb` | continues the BERT adapter run past 4,000 steps on Colab, keeping the weights every 10,000 steps |
| `gallery/` | curated generated images with their prompts, seeds and settings, including failure cases |
| `results/` | the final scores and tables behind the report, including the longer-training and combination experiments |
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
| `prompts/` | eval1000 and subset250 prompt sets with per-prompt seeds | 01 |
| `gen/<run>/` | generated images, manifest, config and scores of one run | 03, 04, 05 |
| `train/<variant>/` | checkpoints, final weights, training and validation logs, progress samples | 04 |
| `features/` | cached Inception features per run | 05 |
| `configs/anchors/` | the six 1,000-prompt anchor configs | 05 |
| `M2_results.zip` | everything needed for the Milestone 2 write-up | 05 |
| `coco_t2i/`, `coco_t2i.zip` | the curated dataset, as a folder and as one archive | 01 |
| `latents/{train,eval}_latents.pt` | VAE posterior mean and std of every image | 01 |
| `embeddings/eval_text.pt` | conditioning for the 1,000 eval prompts | 02 |
| `results/m1/`, `results/m2/` | figures, tables, loop validation, early samples | 01 to 05 |
| `hf/` | Hugging Face model cache (outside Colab) | 01, 02 |

### Command line

```bash
python scripts/prepare_coco.py --out work/coco_t2i --cache work/coco_cache
python scripts/encode_latents.py --data work/coco_t2i --out work/latents
python scripts/encode_text.py --data work/coco_t2i --out work/embeddings/eval_text.pt
python scripts/generate.py --prompts prompts/m1_custom.txt --out results/samples --scheduler ddim --steps 50 --guidance 7.5
```

## Milestone 2

The baseline is DPM-Solver++ 2M, 25 steps, guidance w = 7.5, CLIP final layer and the frozen UNet. Every run in `configs/m2` changes one setting and generates the stratified 250-prompt subset, each prompt with the same stored seed in every run: samplers DDPM, DDIM, PNDM, Euler and DPM-Solver++ at 10, 25, 50 and 100 steps; timestep spacing (linspace, leading, trailing) and Karras sigmas; w in 1, 2, 3, 5, 7.5, 10 and 15; conditioning strength alpha in 0.25 to 1.25; CLIP penultimate layer, BERT with adapter, CLIP with adapter and LoRA. That is 37 runs and 9,250 images; notebook 05 then writes the six 1,000-prompt anchor configs.

The BERT adapter, the CLIP adapter control and LoRA (rank 8 on the attention projections) share one budget: 4,000 optimizer steps at an effective batch of 8, AdamW at 1e-4 with 200 warmup steps, gradient clipping at 1.0 and 10% caption dropout, on the cached VAE latents of the 4,000 training pairs. Training writes `train_log.csv`, `val_log.csv` (a fixed validation loss next to the unchanged model's), progress samples every 1,000 steps and a checkpoint every 250 steps, from which it resumes.

Generated images are saved as JPEG at quality 95, the same encoding as the real eval crops, so both sides of every score go through one pipeline. Each run folder holds a manifest with the seed, timing and safety checker flag of every image.

```bash
python scripts/validate_loop.py
python scripts/run_configs.py --group baseline guidance schedule
python scripts/train.py --variant bert_adapter
python scripts/score_runs.py
```

## Milestone 3

Seven settings are generated on all 1,000 eval prompts: the baseline, the lowest-KID guidance scale and sampler from Milestone 2, conditioning strength 1.25, the CLIP adapter, the BERT adapter and LoRA. The guidance sweep is repeated for the BERT adapter and LoRA, 50 prompts get four seeds under every anchor for diversity, and 50 team-written prompts outside COCO (`prompts/novel50.tsv`) test unseen kinds of prompts. Notebook 06 generates them (a run list per account), notebook 07 scores everything.

| Measure | How |
|---|---|
| FID, KID, Inception Score | one pass of clean-fid's Inception network; IS from its class probabilities; FID with a bootstrap spread, compared only between runs of equal size and next to held-out real photos |
| Precision and recall | improved precision and recall with k = 3, against the real photos of the same prompts |
| Prompt alignment | OpenCLIP ViT-H/14 CLIP score, and object recall: the share of COCO objects named in the caption and annotated in the photo that a Faster R-CNN finds in the generated image |
| Diversity | mean pairwise LPIPS between four seeds of a prompt |
| Comparisons | paired bootstrap of the difference from the baseline on the same prompts and seeds |

Outputs go to `results/m3/` in the Drive folder and into `M3_results.zip`: `scores_m3.csv`, `table1_anchors.csv` to `table5_novel_prompts.csv`, `paired_vs_baseline.csv`, figures `fig1` to `fig9` and galleries `gallery1` to `gallery6`.

## Milestone 4

### Results

Here are the seven settings on all 1,000 unseen COCO captions, next to 1,000 held-out real photos. FID and KID are measured against the real evaluation photos, the CLIP score uses OpenCLIP ViT-H/14, and times are on a T4.

| Setting | FID | KID × 1000 | CLIP score | Object recall | s / image |
|---|---|---|---|---|---|
| Baseline (w = 7.5, DPM-Solver++ 2M, 25 steps) | 65.9 | 5.24 | 34.2 | 0.89 | 3.7 |
| Guidance w = 2 | 64.7 | 1.66 | 31.5 | 0.81 | 3.5 |
| DDIM, 10 steps | 68.0 | 4.08 | 33.8 | 0.86 | 1.7 |
| Conditioning strength α = 1.25 | 69.1 | 4.50 | 35.3 | 0.90 | 3.6 |
| CLIP + adapter | 64.2 | 4.10 | 30.9 | 0.86 | 3.8 |
| BERT + adapter | 79.7 | 7.10 | 16.9 | 0.51 | 4.3 |
| LoRA, rank 8 | 65.6 | 5.35 | 33.4 | 0.88 | 4.0 |
| Real photos | 58.1 | 0.16 | 31.2 | 0.94 | |

At an equal 4,000-step budget the text representation dominates. BERT with the adapter loses 17.3 CLIP points and 38 points of object recall against CLIP, although its validation loss is within 0.0006 of CLIP's, and no guidance scale recovers the gap. Guidance saturates: alignment stops improving above w = 7.5 while fidelity keeps getting worse. No setting wins on every axis. Strength 1.25 is best for alignment (+1.09 CLIP points on COCO and +2.05 on the 50 unseen prompts), w = 2 for realism and DDIM with 10 steps for speed, at half the time per image.

### Longer training

To test whether BERT was simply under-trained, both adapters were continued from 4,000 to 40,000 steps on an H200 of the Explorer cluster, with the same data and settings. The trainer keeps the weights every 10,000 steps, and `scripts/eval_long_training.py` generates and scores each of them on the same 1,000 prompts and 50 own prompts with the same seeds as Milestone 3.

| Steps | BERT + adapter | CLIP + adapter |
|---|---|---|
| 4,000 | 16.9 / 0.51 / 79.7 | 30.9 / 0.86 / 64.2 |
| 10,000 | 20.7 / 0.69 / 72.2 | 31.4 / 0.88 / 68.4 |
| 20,000 | 23.8 / 0.77 / 70.4 | 31.5 / 0.88 / 65.5 |
| 30,000 | 25.1 / 0.84 / 68.6 | 31.3 / 0.89 / 65.2 |
| 40,000 | 26.0 / 0.87 / 66.1 | 31.9 / 0.90 / 62.6 |

Each cell is CLIP score / object recall / FID on the 1,000 eval prompts. The CLIP baseline without an adapter scores 34.2 / 0.89 / 65.9.

BERT improves at every milestone. From 4,000 to 40,000 steps its CLIP score rises by 9.1 points [8.7, 9.6], its object recall reaches 0.87 and its FID no longer differs from the baseline (+0.2 [-3.5, +1.3]). The CLIP adapter control gains only 1.0 CLIP point, although its FID of 62.6 becomes the best of any setting. BERT still trails the baseline by 8.2 CLIP points, and on the 50 prompts outside COCO it reaches only 16.2 against 36.6. Its validation loss stayed at 0.1535 throughout, so the loss gave no sign of the gain. LoRA, continued the same way to 40,000 steps, changes on no measure (CLIP -0.22 [-0.50, +0.05] against its 4,000-step weights), so its short budget was not its limit.

To repeat it, rerun the training with more steps (it resumes from the 4,000-step checkpoint) and score the milestones:

```
python scripts/train.py --variant bert_adapter --steps 40000
python scripts/eval_long_training.py --ref REF_DIR --variant bert_adapter --steps 10000 20000 30000 40000
```

### Combining strength and guidance

Strength and guidance both push the image toward the prompt, and pushing hard with guidance makes images harsh. `scripts/eval_combos.py` combines the settings that each won one measure, generates them on the 250-prompt subset next to a regenerated baseline, and ranks them by a rule fixed before any result: the highest CLIP score among combinations whose KID is no higher than the baseline's. The two best new combinations are then scored on all 1,000 prompts and the 50 own prompts.

| Setting | CLIP score | Object recall | FID | KID x 1000 | Own 50 prompts |
|---|---|---|---|---|---|
| Baseline, w = 7.5 | 34.2 | 0.89 | 65.9 | 5.24 | 36.6 |
| Strength α = 1.25 | 35.3 | 0.90 | 69.1 | 4.50 | 38.6 |
| α = 1.25 with w = 5 | 35.3 | 0.915 | 67.0 | 3.52 | 38.8 |
| α = 1.25 with w = 3 | 34.7 | 0.90 | 64.9 | 2.05 | 37.7 |

Strength 1.25 with guidance 5 is our best setting. Against the baseline it gains 1.07 CLIP points [+0.82, +1.31], 0.023 in object recall [+0.004, +0.041] and 2.29 points on the own prompts [+1.28, +3.28], while its FID does not differ (+1.1 [-0.2, +3.5]); against strength 1.25 alone its FID is 2.1 lower. Strength 1.5 fails the rule on KID (6.71), and the 40,000-step CLIP adapter loses about 2.2 CLIP points in every combination. These runs were made on an H200; the regenerated baseline matches the T4 run (CLIP difference -0.04 [-0.20, +0.09]). The selection prompts are part of the evaluation set, so the own prompts are the unbiased check.

```
python scripts/eval_combos.py --ref REF_DIR select --confirm-top 2
```

### Live demo

`notebooks/08_m4_live_demo.ipynb` (code in `t2i/demo.py`) runs a Gradio app with three tabs:

| Tab | What it does |
|---|---|
| Compare text representations | runs one prompt through CLIP (baseline), CLIP at strength 1.25, CLIP + adapter, BERT + adapter and LoRA, all from the same seed, and shows each image's CLIP score |
| Guidance sweep | runs one text representation at w = 1, 2, 5, 7.5 and 15 |
| Explore settings | lets you pick any text representation, sampler (DPM-Solver++ 2M, DDIM, Euler, PNDM, DDPM), step count (10 to 100), guidance, conditioning strength (0.25 to 1.5) and up to four consecutive seeds |

To run it on Colab:

1. Choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all. The first run installs the packages and downloads about 7 GB of models, which takes 5 to 8 minutes. The status line under the images shows how long each request took; in the batch runs a T4 took about 3.7 s per image.
2. Make sure the trained weights `train/clip_adapter/final.pt`, `train/bert_adapter/final.pt` and `train/lora/final.pt` are in `MyDrive/IE7615_Generative/`. Notebook 04 writes them after 4,000 steps. The notebook uses the 40,000-step adapters by default (`ADAPTER_STEPS = 40000`): put `bert_adapter_40k_final.pt` and `clip_adapter_40k_final.pt`, the `final.pt` files of the longer runs, in `MyDrive/IE7615_Generative/` itself. With `ADAPTER_STEPS = 4000` it uses the ones in `train/`.
3. The launch cell shows the demo inside the notebook. With `SHARE = True` it also prints a public gradio.live link, which anyone holding it can use while the runtime is alive, so shut the runtime down after presenting. `SCORE = False` skips the 3.9 GB CLIP scorer.
4. If the link fails, the fallback cell runs the same comparison without Gradio.

On the Explorer cluster or a local GPU, the notebook reads `T2I_STORE` like the other notebooks.

The safety checker runs on every image, and blocked images are labelled. Every request is logged with its settings, scores and images to `results/m4/demo/` (`demo_log.jsonl` and `images/`). The notebook's last cell lists the prompts typed during the demo.

### Gallery

[`gallery/`](gallery/) holds curated generated images with their prompts, seeds and settings. It has highlights, one prompt under four text representations, the 50 prompts written outside COCO, the guidance and strength sweeps, failure cases, and the best setting (strength 1.25 with w = 5) next to the BERT adapter at 4,000 and 40,000 steps. Every image in it is generated, and none is a COCO photo.

### Ethical reflection

The final report's ethical reflection covers four topics:
- the consent and provenance of Stable Diffusion's training data: Runway has withdrawn the original v1.5 repository, and this project loads the same weights from the community mirror listed under Models
- stereotypes that our metrics cannot see
- the limits of the safety checker
- the compute cost: about 25 T4 GPU-hours to generate the 19,550 images and about 3.5 H200 GPU-hours for the longer training

## Data

The subset comes from COCO Captions 2017: 4,000 images from train2017 for fine-tuning and 1,000 from val2017 for evaluation. Images are balanced across the 12 COCO supercategories by the supercategory that covers the most area, grayscale images and images under 320 px or wider than 2:1 are removed, and the rest are center cropped to 512 x 512. For the diffusion model the pixels are scaled to [-1, 1] and encoded once by the Stable Diffusion VAE into 4 x 64 x 64 latents. Captions are normalised, limited to 5 to 40 words and 77 CLIP tokens and deduplicated per image. On the train split only, the 2% that agree least with their image under CLIP ViT-B/32 are dropped; the eval split is never filtered by a CLIP model. Each image keeps at least 3 captions, and one of them is its primary prompt.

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
| Embedding analysis and retrieval | CLIP ViT-L/14 image and text towers | `openai/clip-vit-large-patch14` |
| Caption filter, train split only | CLIP ViT-B/32 | `openai/clip-vit-base-patch32` |
| Prompt alignment score | OpenCLIP ViT-H/14 | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` |
| Safety checker | Stable Diffusion v1.5 safety checker | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Alternative text encoder | BERT base uncased (110M) | `bert-base-uncased` |

## Reproducibility

Library versions are pinned in `requirements.txt`, and PyTorch 2.14.1 with CUDA 12.6 is used on the cluster and on local GPUs. The subset sampling, the primary caption choice and every generation use seed 42 (generation uses 42 plus the prompt index). Initial noise is drawn with a CPU generator, so a seed gives the same starting latent on any GPU. Notebook 02 checks our sampling loop against `diffusers.StableDiffusionPipeline` built from the same modules and reports the largest pixel difference.

## Licenses

Stable Diffusion v1.5 is released under the CreativeML OpenRAIL-M license, which restricts harmful uses. COCO annotations are CC BY 4.0, and the images remain under their original Flickr licenses.
