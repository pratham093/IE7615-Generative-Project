# Results

The scores behind every table and figure in the final report. The generated images themselves (19,550 in the main study) stay in the team's Drive folder under `gen/<run>/`; a curated selection is in [`../gallery`](../gallery).

| File | Contents |
|---|---|
| `report_tables.json` | The numbers printed in the final report's tables |
| `m3/table1_anchors.csv` | Seven settings on all 1,000 evaluation prompts: FID, KID, IS, precision and recall, CLIP score, object recall, LPIPS, time per image, with intervals and paired differences |
| `m3/table2_sweeps.csv` | Every one-factor run on the 250-prompt subset (guidance, strength, samplers by steps, schedules, text representations) |
| `m3/table3_guidance_by_embedding.csv` | The guidance sweep repeated for the BERT adapter and LoRA |
| `m3/table4_prompt_types.csv` | Results by prompt type (counting, spatial, colour, text) |
| `m3/table5_novel_prompts.csv` | CLIP score on the 50 prompts written outside COCO |
| `m3/scores_m3.csv` | Raw scores of every run |
| `m3/paired_vs_baseline.csv`, `.json` | Paired bootstrap differences from the baseline |
| `m3/diversity.json` | LPIPS diversity over four seeds per prompt |
| `m3/novel_prompts.json` | Per-image CLIP scores on the 50 own prompts |
| `m3/loop_validation_matched.json` | Our guidance loop against `diffusers.StableDiffusionPipeline`: largest difference 0 in all 34 checks |
| `m3/real_references.json` | Real-photo references (FID floor, KID, IS) and the COCO objects named in each caption |
| `m4_long_training/*_long.json` | BERT adapter, CLIP adapter and LoRA scored at 10,000, 20,000, 30,000 and 40,000 steps, with paired differences against their 4,000-step weights and the baseline |
| `m4_combinations/combos.json` | The selection of combined settings on 250 prompts (rule fixed in advance) and the confirmation of the two best on 1,000 prompts and the 50 own prompts |

`scripts/score_runs.py`, `notebooks/07_m3_evaluation.ipynb`, `scripts/eval_long_training.py` and `scripts/eval_combos.py` write these files.
