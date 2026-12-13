# Curated gallery

**Every image on this page is AI-generated.** All of them come from Stable Diffusion v1.5, with its UNet and VAE frozen, run through our classifier-free guidance loop (`t2i/diffusion.py`). None is a photograph, and no COCO photo is stored here.

Unless a caption says otherwise, the images use the baseline settings:

- sampler: DPM-Solver++ 2M, 25 steps
- guidance w = 7.5 and conditioning strength α = 1
- text encoder: the final layer of CLIP ViT-L/14

Each prompt keeps one stored seed in every setting, so images in a row differ only in the setting. A black square is an image the Stable Diffusion safety checker blocked.

The COCO images in sections 1 and 2 are full size (512 × 512). The tiles in sections 3 and 5 are cut from image grids made for the final report, so they are about 210 to 250 px. The CLIP + adapter and BERT + adapter images in sections 1 to 5 come from the 4,000-step adapters; section 6 adds the best setting and the BERT adapter trained for 40,000 steps.

## 1. Highlights

<table>
<tr>
<td><img src="coco/2_stuffed-animals_clip.jpg" width="260" alt="Generated: three teddy bears on a bed"></td>
<td><img src="coco/4_brick-street_clip.jpg" width="260" alt="Generated: a street lined with red brick buildings"></td>
<td><img src="coco/8_statue-kite_clip.jpg" width="260" alt="Generated: a statue of a person and a child"></td>
</tr>
<tr>
<td><i>Three stuffed animals are sitting on a bed</i><br>CLIP, baseline</td>
<td><i>A street with a row of older red brick building on one side</i><br>CLIP, baseline</td>
<td><i>A statue of a person holding an kite next to a child</i><br>CLIP, baseline</td>
</tr>
<tr>
<td><img src="coco/3_purple-room_lora.jpg" width="260" alt="Generated: a bedroom with purple walls and a purple bed"></td>
<td><img src="coco/5_sheep-wool_lora.jpg" width="260" alt="Generated: a sheep next to a pile of wool"></td>
<td><img src="coco/6_surfboards_clip-adapter.jpg" width="260" alt="Generated: two surfboards on a beach"></td>
</tr>
<tr>
<td><i>A room with purple walls, carpet and bed comforter</i><br>LoRA</td>
<td><i>A sheep inspects a big pile of shaved sheep wool</i><br>LoRA</td>
<td><i>Several items including two surf boards on the beach</i><br>CLIP + adapter</td>
</tr>
</table>

The prompts are COCO val2017 captions copied exactly, typos included. No caption or image from the evaluation set was used in training.

## 2. One prompt, one seed, four text representations

Eight evaluation captions, one for each of eight COCO supercategories. Within a row, every image starts from the same noise.

| Prompt (supercategory, seed) | CLIP (baseline) | CLIP + adapter | BERT + adapter | LoRA |
|---|---|---|---|---|
| *An upside down stop sign by the road* (outdoor, 10002) | <img src="coco/1_stop-sign_clip.jpg" width="150"> | <img src="coco/1_stop-sign_clip-adapter.jpg" width="150"> | <img src="coco/1_stop-sign_bert-adapter.jpg" width="150"> | <img src="coco/1_stop-sign_lora.jpg" width="150"> |
| *Three stuffed animals are sitting on a bed* (indoor, 10003) | <img src="coco/2_stuffed-animals_clip.jpg" width="150"> | <img src="coco/2_stuffed-animals_clip-adapter.jpg" width="150"> | <img src="coco/2_stuffed-animals_bert-adapter.jpg" width="150"> | <img src="coco/2_stuffed-animals_lora.jpg" width="150"> |
| *A room with purple walls, carpet and bed comforter* (furniture, 10005) | <img src="coco/3_purple-room_clip.jpg" width="150"> | <img src="coco/3_purple-room_clip-adapter.jpg" width="150"> | <img src="coco/3_purple-room_bert-adapter.jpg" width="150"> | <img src="coco/3_purple-room_lora.jpg" width="150"> |
| *A street with a row of older red brick building on one side* (vehicle, 10015) | <img src="coco/4_brick-street_clip.jpg" width="150"> | <img src="coco/4_brick-street_clip-adapter.jpg" width="150"> | <img src="coco/4_brick-street_bert-adapter.jpg" width="150"> | <img src="coco/4_brick-street_lora.jpg" width="150"> |
| *A sheep inspects a big pile of shaved sheep wool* (animal, 10029) | <img src="coco/5_sheep-wool_clip.jpg" width="150"> | <img src="coco/5_sheep-wool_clip-adapter.jpg" width="150"> | <img src="coco/5_sheep-wool_bert-adapter.jpg" width="150"> | <img src="coco/5_sheep-wool_lora.jpg" width="150"> |
| *Several items including two surf boards on the beach* (accessory, 10042) | <img src="coco/6_surfboards_clip.jpg" width="150"> | <img src="coco/6_surfboards_clip-adapter.jpg" width="150"> | <img src="coco/6_surfboards_bert-adapter.jpg" width="150"> | <img src="coco/6_surfboards_lora.jpg" width="150"> |
| *A close-up image of a multi media device* (electronic, 10052) | <img src="coco/7_media-device_clip.jpg" width="150"> | <img src="coco/7_media-device_clip-adapter.jpg" width="150"> | <img src="coco/7_media-device_bert-adapter.jpg" width="150"> | <img src="coco/7_media-device_lora.jpg" width="150"> |
| *A statue of a person holding an kite next to a child* (sports, 10057) | <img src="coco/8_statue-kite_clip.jpg" width="150"> | <img src="coco/8_statue-kite_clip-adapter.jpg" width="150"> | <img src="coco/8_statue-kite_bert-adapter.jpg" width="150"> | <img src="coco/8_statue-kite_lora.jpg" width="150"> |

What to look for:
- BERT + adapter keeps the kind of scene but often loses the named object: no stop sign, no sheep, no statue. Its CLIP score on all 1,000 prompts is 16.9 at 4,000 steps and 26.0 after 40,000 steps, against 34.2 for the baseline.
- LoRA stays close to the baseline.
- The black square for the statue prompt is an image the safety checker blocked; with this prompt it is very likely a false positive.

## 3. Prompts written outside COCO

The team wrote 50 prompts of seven kinds that do not come from COCO. Here is one prompt of each kind, under conditioning strength 1.25 (the best setting for alignment) and under the baseline.

| Kind | Prompt | Strength α = 1.25 | Baseline |
|---|---|---|---|
| composition | *A red cube sitting on top of a blue sphere on a wooden table* | <img src="unseen/composition_strength1.25.jpg" width="170"> | <img src="unseen/composition_baseline.jpg" width="170"> |
| counting | *Three green apples in a white ceramic bowl* | <img src="unseen/counting_strength1.25.jpg" width="170"> | <img src="unseen/counting_baseline.jpg" width="170"> |
| text | *A wooden sign that says OPEN hanging on a shop door* | <img src="unseen/text_strength1.25.jpg" width="170"> | <img src="unseen/text_baseline.jpg" width="170"> |
| style | *A watercolor painting of a lighthouse on a cliff at sunset* | <img src="unseen/style_strength1.25.jpg" width="170"> | <img src="unseen/style_baseline.jpg" width="170"> |
| animal | *A koala holding a cup of tea in a eucalyptus tree* | <img src="unseen/animal_strength1.25.jpg" width="170"> | <img src="unseen/animal_baseline.jpg" width="170"> |
| scene | *A cozy cabin interior with a fireplace and a sleeping cat* | <img src="unseen/scene_strength1.25.jpg" width="170"> | <img src="unseen/scene_baseline.jpg" width="170"> |
| object | *A vintage typewriter on a desk next to a cup of pencils* | <img src="unseen/object_strength1.25.jpg" width="170"> | <img src="unseen/object_baseline.jpg" width="170"> |

What the strength 1.25 row gets right and wrong:
- It is the only setting that includes the cup of tea and comes close to spelling OPEN.
- Every setting puts the sphere on top of the cube instead of the reverse.
- None draws the cup of pencils.

The same tiles for all five settings are in [`unseen/unseen_prompts_grid.jpg`](unseen/unseen_prompts_grid.jpg) and in `unseen/<kind>_<setting>.jpg`.

Mean CLIP score on all 50 prompts:

| Setting | Mean CLIP score |
|---|---|
| Strength α = 1.25 | 38.6 |
| Baseline | 36.6 |
| LoRA | 35.0 |
| CLIP + adapter | 33.1 |
| BERT + adapter | 9.1 |

BERT + adapter here is the 4,000-step adapter; after 40,000 steps it scores 16.2.

## 4. Turning one knob

![Generated images for three prompts at guidance scales 1 to 15](sweeps/guidance_sweep.jpg)

*Guidance scale w from 1 to 15, same seed in every column.*
- Low guidance: below w = 3 the prompt is followed only loosely.
- High guidance: above w = 7.5 alignment stops improving while colours oversaturate.
- Realism: on 250 prompts, KID is lowest at w = 2 (1.52) and rises to 6.83 at w = 15.

![Generated images for three prompts at conditioning strengths 0.25 to 1.25](sweeps/strength_sweep.jpg)

*Conditioning strength α from 0.25 to 1.25, which scales the prompt embedding towards or away from the empty prompt.*
- α = 0.25: the prompt is nearly ignored (CLIP score 10.4).
- α = 1.25: the best alignment of any single change (35.4).

## 5. Where it fails

These are baseline images for the counting, spatial and text prompts with the lowest object recall. Object recall is the share of the objects named in the caption that a Faster R-CNN detector finds in the image.

| | | |
|---|---|---|
| <img src="failures/pub-sign.jpg" width="210"><br>*A sign with the word "Pub" hangs above several liquor bottles*<br>No bottles; the text is garbled. Recall 0.00 | <img src="failures/museum-displays.jpg" width="210"><br>*Several museum displays of baseball uniforms and bats*<br>Uniforms but no bats. Recall 0.00 | <img src="failures/two-monitors.jpg" width="210"><br>*A desk with two monitors and a laptop on it*<br>One monitor and no laptop. Recall 0.00 |
| <img src="failures/pizza-box.jpg" width="210"><br>*A pizza sitting on top of a pizza box covered in cheese*<br>Blocked by a safety-checker false positive | <img src="failures/beer-bananas.jpg" width="210"><br>*A variety of beer sitting behind some bananas*<br>The bananas are missing. Recall 0.00 | <img src="failures/red-dress.jpg" width="210"><br>*A woman in a red dress standing on top of a lush green field*<br>The figure is cut off and the detector finds no person. Recall 0.00 |
| <img src="failures/traffic-light.jpg" width="210"><br>*A traffic light and sign on a street corner*<br>No recognisable traffic light. Recall 0.00 | <img src="failures/upside-down-stop.jpg" width="210"><br>*An upside down stop sign by the road*<br>Drawn upright and spelled SOP. Recall 1.00 | <img src="failures/stop-behind-fence.jpg" width="210"><br>*The stop sign is behind the fence instead of on the street*<br>Spelled STOOP. Recall 1.00 |

How the failures fall:
- Dropped objects and counts: second objects and exact counts are left out.
- Text: words are misspelled.
- Orientation and relations: these are ignored.
- Lenient metric: object recall only checks that objects are present, so it scores some of these failures as perfect.

The safety checker overall:
- It blacked out 164 of the 18,250 scored images (0.9%), harmless ones included.
- It only targets sexual content, so it is not a general safeguard. See the ethical reflection in the final report.

## 6. The best setting and the longer-trained BERT adapter

These come from the two follow-up experiments. The best setting is conditioning strength 1.25 with guidance w = 5: on all 1,000 evaluation prompts it gains 1.07 CLIP points and 2.3 points of object recall over the baseline with no significant change in FID. BERT + adapter, 40k is the BERT adapter trained for 40,000 steps on the same 4,000 COCO pairs instead of 4,000 steps. Each row uses one prompt and one seed. The baseline and 4,000-step images were generated on a T4 and the new ones on an H200; with the same seeds the two GPUs give the same scores (CLIP difference -0.04 [-0.20, +0.09] on 250 prompts), although single images can differ slightly.

COCO evaluation captions:

| Prompt | Baseline | Best: strength 1.25, w = 5 | BERT + adapter, 4k | BERT + adapter, 40k |
|---|---|---|---|---|
| *An upside down stop sign by the road* | <img src="coco/1_stop-sign_clip.jpg" width="150"> | <img src="coco/1_stop-sign_best.jpg" width="150"> | <img src="coco/1_stop-sign_bert-adapter.jpg" width="150"> | <img src="coco/1_stop-sign_bert-adapter-40k.jpg" width="150"> |
| *Three stuffed animals are sitting on a bed* | <img src="coco/2_stuffed-animals_clip.jpg" width="150"> | <img src="coco/2_stuffed-animals_best.jpg" width="150"> | <img src="coco/2_stuffed-animals_bert-adapter.jpg" width="150"> | <img src="coco/2_stuffed-animals_bert-adapter-40k.jpg" width="150"> |
| *A room with purple walls, carpet and bed comforter* | <img src="coco/3_purple-room_clip.jpg" width="150"> | <img src="coco/3_purple-room_best.jpg" width="150"> | <img src="coco/3_purple-room_bert-adapter.jpg" width="150"> | <img src="coco/3_purple-room_bert-adapter-40k.jpg" width="150"> |
| *A street with a row of older red brick building on one side* | <img src="coco/4_brick-street_clip.jpg" width="150"> | <img src="coco/4_brick-street_best.jpg" width="150"> | <img src="coco/4_brick-street_bert-adapter.jpg" width="150"> | <img src="coco/4_brick-street_bert-adapter-40k.jpg" width="150"> |
| *A sheep inspects a big pile of shaved sheep wool* | <img src="coco/5_sheep-wool_clip.jpg" width="150"> | <img src="coco/5_sheep-wool_best.jpg" width="150"> | <img src="coco/5_sheep-wool_bert-adapter.jpg" width="150"> | <img src="coco/5_sheep-wool_bert-adapter-40k.jpg" width="150"> |
| *Several items including two surf boards on the beach* | <img src="coco/6_surfboards_clip.jpg" width="150"> | <img src="coco/6_surfboards_best.jpg" width="150"> | <img src="coco/6_surfboards_bert-adapter.jpg" width="150"> | <img src="coco/6_surfboards_bert-adapter-40k.jpg" width="150"> |
| *A close-up image of a multi media device* | <img src="coco/7_media-device_clip.jpg" width="150"> | <img src="coco/7_media-device_best.jpg" width="150"> | <img src="coco/7_media-device_bert-adapter.jpg" width="150"> | <img src="coco/7_media-device_bert-adapter-40k.jpg" width="150"> |
| *A statue of a person holding an kite next to a child* | <img src="coco/8_statue-kite_clip.jpg" width="150"> | <img src="coco/8_statue-kite_best.jpg" width="150"> | <img src="coco/8_statue-kite_bert-adapter.jpg" width="150"> | <img src="coco/8_statue-kite_bert-adapter-40k.jpg" width="150"> |

Our own prompts outside COCO:

| Prompt | Baseline | Best: strength 1.25, w = 5 | BERT + adapter, 4k | BERT + adapter, 40k |
|---|---|---|---|---|
| *A red cube sitting on top of a blue sphere on a wooden table* | <img src="unseen/composition_baseline.jpg" width="150"> | <img src="unseen/composition_best.jpg" width="150"> | <img src="unseen/composition_bert-adapter.jpg" width="150"> | <img src="unseen/composition_bert-adapter-40k.jpg" width="150"> |
| *Three green apples in a white ceramic bowl* | <img src="unseen/counting_baseline.jpg" width="150"> | <img src="unseen/counting_best.jpg" width="150"> | <img src="unseen/counting_bert-adapter.jpg" width="150"> | <img src="unseen/counting_bert-adapter-40k.jpg" width="150"> |
| *A wooden sign that says OPEN hanging on a shop door* | <img src="unseen/text_baseline.jpg" width="150"> | <img src="unseen/text_best.jpg" width="150"> | <img src="unseen/text_bert-adapter.jpg" width="150"> | <img src="unseen/text_bert-adapter-40k.jpg" width="150"> |
| *A watercolor painting of a lighthouse on a cliff at sunset* | <img src="unseen/style_baseline.jpg" width="150"> | <img src="unseen/style_best.jpg" width="150"> | <img src="unseen/style_bert-adapter.jpg" width="150"> | <img src="unseen/style_bert-adapter-40k.jpg" width="150"> |
| *A koala holding a cup of tea in a eucalyptus tree* | <img src="unseen/animal_baseline.jpg" width="150"> | <img src="unseen/animal_best.jpg" width="150"> | <img src="unseen/animal_bert-adapter.jpg" width="150"> | <img src="unseen/animal_bert-adapter-40k.jpg" width="150"> |
| *A cozy cabin interior with a fireplace and a sleeping cat* | <img src="unseen/scene_baseline.jpg" width="150"> | <img src="unseen/scene_best.jpg" width="150"> | <img src="unseen/scene_bert-adapter.jpg" width="150"> | <img src="unseen/scene_bert-adapter-40k.jpg" width="150"> |
| *A vintage typewriter on a desk next to a cup of pencils* | <img src="unseen/object_baseline.jpg" width="150"> | <img src="unseen/object_best.jpg" width="150"> | <img src="unseen/object_bert-adapter.jpg" width="150"> | <img src="unseen/object_bert-adapter-40k.jpg" width="150"> |

What changes:
- The best setting keeps the baseline's composition and adds what the prompt asked for: the statue holds a kite, the koala holds its cup of tea, the sleeping cat appears by the fireplace and the sign comes closer to spelling OPEN.
- It does not fix relations: the blue sphere still sits on the red cube.
- BERT at 40,000 steps now draws the named object far more often on COCO captions: a correctly spelled STOP sign (still upright), the sheep, the surfboards and a child with a kite. It still misses the purple room.
- On our own prompts BERT at 40,000 steps still drifts (an abstract scene for the lighthouse, a bird instead of the koala), in line with its mean CLIP score of 16.2 there against 36.6 for the baseline and 38.8 for the best setting.

## Reproducing and extending

- COCO samples (sections 1 and 2): the full-size images come from `results_m2/early_samples` in `M2_results.zip`; `prompts.json` there lists each prompt, its COCO id and its seed.
- Score tables: notebook 07 writes them, together with the galleries `gallery1` to `gallery6` in `results/m3/` of the Drive folder.
- New images: the live demo, `notebooks/08_m4_live_demo.ipynb`, makes them for any prompt from the same seed under every setting.

All 19,550 generated images live in the team's Drive folder under `gen/<run>/`, not in this repository.
