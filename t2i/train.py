"""Training for the three trained variants, all with the UNet and VAE frozen except where LoRA adds weights.

bert_adapter  BERT-base states -> TextAdapter -> UNet
clip_adapter  CLIP final-layer states -> the same TextAdapter -> UNet (control)
lora          CLIP final-layer states -> UNet with rank-8 LoRA on the attention projections

Same step budget, batch, optimizer and caption dropout for all three; standard noise-prediction loss.
"""
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from diffusers.training_utils import cast_training_params
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from .adapter import TextAdapter, clip_channel_stats
from .conditioning import lora_config
from .config import SD_MODEL, SEED
from .diffusion import LatentDiffusion, load_unet, load_vae
from .text import BertTextEncoder, ClipTextEncoder
from .utils import read_jsonl, to_pil

VARIANTS = ("bert_adapter", "clip_adapter", "lora")


@dataclass
class TrainConfig:
    variant: str
    steps: int = 4000
    batch_size: int = 8
    micro_batch: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-2
    warmup: int = 200
    caption_dropout: float = 0.1
    lora_rank: int = 8
    grad_clip: float = 1.0
    log_every: int = 10
    val_every: int = 250
    val_size: int = 64
    ckpt_every: int = 250
    sample_every: int = 1000
    seed: int = SEED


class Trainer:
    def __init__(self, cfg, data_dir, latent_dir, out_dir, device="cuda"):
        if cfg.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if cfg.batch_size % cfg.micro_batch:
            raise ValueError("batch_size must be a multiple of micro_batch")
        self.cfg, self.device = cfg, torch.device(device)
        self.out = Path(out_dir) / cfg.variant
        (self.out / "samples").mkdir(parents=True, exist_ok=True)

        meta = read_jsonl(Path(data_dir) / "metadata.jsonl")
        self.train_rows = [r for r in meta if r["split"] == "train"]
        val_rows = [r for r in meta if r["split"] == "eval"][:cfg.val_size]
        lat = torch.load(Path(latent_dir) / "train_latents.pt")
        assert lat["image_id"] == [r["image_id"] for r in self.train_rows], "train latents do not match metadata"
        vlat = torch.load(Path(latent_dir) / "eval_latents.pt")
        assert vlat["image_id"][:cfg.val_size] == [r["image_id"] for r in val_rows], "eval latents do not match"
        self.sf = lat["scaling_factor"]
        self.mean = lat["mean"].to(self.device)
        self.std = lat["std"].to(self.device)
        self.val_lat = (vlat["mean"][:cfg.val_size].float() * self.sf).to(self.device)
        self.val_caps = [r["caption"] for r in val_rows]

        self.unet = load_unet(SD_MODEL, device, torch.float16)
        self.unet.requires_grad_(False)
        self.unet.enable_gradient_checkpointing()
        self.noise_sched = DDPMScheduler.from_config(DDPMScheduler.load_config(SD_MODEL, subfolder="scheduler"))
        self.clip = ClipTextEncoder(device=device)
        self.bert = BertTextEncoder(device=device) if cfg.variant == "bert_adapter" else None

        self.adapter = None
        if cfg.variant == "lora":
            self.unet.add_adapter(lora_config(cfg.lora_rank))
            cast_training_params(self.unet, dtype=torch.float32)
            params = [p for p in self.unet.parameters() if p.requires_grad]
        else:
            self.adapter = TextAdapter().to(self.device)
            mean, std = clip_channel_stats(self.clip, [r["caption"] for r in self.train_rows])
            self.adapter.init_output_stats(mean.to(self.device), std.to(self.device))
            params = list(self.adapter.parameters())
        self.params = params
        self.n_params = sum(p.numel() for p in params)
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.lr_sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / cfg.warmup))
        self.scaler = torch.amp.GradScaler("cuda")

        self.step = 0
        self.rng = random.Random(cfg.seed)
        self.gen = torch.Generator(self.device).manual_seed(cfg.seed)
        self.order, self.pos, self.epoch = [], 0, 0
        self.sampler = None
        self._resume()

    def trainable_state(self):
        if self.adapter is not None:
            return {k: v.detach().cpu() for k, v in self.adapter.state_dict().items()}
        return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(self.unet).items()}

    def _load_trainable(self, state):
        if self.adapter is not None:
            self.adapter.load_state_dict(state)
        else:
            set_peft_model_state_dict(self.unet, state)

    def _resume(self):
        path = self.out / "last.pt"
        if not path.exists():
            (self.out / "config.json").write_text(json.dumps(asdict(self.cfg), indent=1))
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        # a run may be continued to more steps; everything else must match
        same = lambda d: {k: v for k, v in d.items() if k not in ("micro_batch", "steps")}
        if same(ck["config"]) != same(asdict(self.cfg)):
            raise ValueError(f"{path} was trained with a different config; use a new output folder")
        self._load_trainable(ck["weights"])
        self.opt.load_state_dict(ck["opt"])
        self.scaler.load_state_dict(ck["scaler"])
        self.lr_sched.load_state_dict(ck["lr_sched"])
        self.step, self.order, self.pos, self.epoch = ck["step"], ck["order"], ck["pos"], ck["epoch"]
        self.rng.setstate(ck["rng"])
        self.gen.set_state(ck["gen"])
        print(f"resumed {self.cfg.variant} at step {self.step}")

    def _save(self):
        ck = {"config": asdict(self.cfg), "weights": self.trainable_state(), "opt": self.opt.state_dict(),
              "scaler": self.scaler.state_dict(), "lr_sched": self.lr_sched.state_dict(), "step": self.step,
              "order": self.order, "pos": self.pos, "epoch": self.epoch, "rng": self.rng.getstate(),
              "gen": self.gen.get_state()}
        tmp = self.out / "last.pt.tmp"
        torch.save(ck, tmp)
        tmp.replace(self.out / "last.pt")
        if self.step % 10000 == 0:
            # milestone weights, so a long run can be evaluated at several lengths
            torch.save({"variant": self.cfg.variant, "config": asdict(self.cfg), "step": self.step,
                        "weights": self.trainable_state()}, self.out / f"weights_{self.step}.pt")

    def _next_indices(self, n):
        idx = []
        while len(idx) < n:
            if self.pos >= len(self.order):
                self.order = list(range(len(self.train_rows)))
                self.rng.shuffle(self.order)
                self.pos, self.epoch = 0, self.epoch + 1
            idx.append(self.order[self.pos])
            self.pos += 1
        return idx

    def _caption(self, i):
        if self.rng.random() < self.cfg.caption_dropout:
            return ""
        return self.rng.choice(self.train_rows[i]["captions"])

    def condition(self, captions, trained=True):
        if not trained or self.cfg.variant == "lora":
            return self.clip.states(captions)[0]
        h, mask = (self.bert if self.cfg.variant == "bert_adapter" else self.clip).states(captions)
        return self.adapter(h.float(), mask)

    def _loss(self, latents, captions, gen, timesteps=None, trained=True):
        noise = torch.randn(latents.shape, generator=gen, device=self.device)
        if timesteps is None:
            timesteps = torch.randint(0, self.noise_sched.config.num_train_timesteps, (len(latents),),
                                      generator=gen, device=self.device)
        noisy = self.noise_sched.add_noise(latents, noise, timesteps)
        with torch.autocast("cuda", dtype=torch.float16):
            cond = self.condition(captions, trained)
            pred = self.unet(noisy.half(), timesteps, encoder_hidden_states=cond.half()).sample
        return F.mse_loss(pred.float(), noise)

    @torch.no_grad()
    def val_loss(self, trained=True):
        """Loss on fixed eval latents, captions, noise and evenly spaced timesteps; used for monitoring only."""
        gen = torch.Generator(self.device).manual_seed(1234)
        n = len(self.val_lat)
        steps = torch.linspace(0, self.noise_sched.config.num_train_timesteps - 1, n).round().long().to(self.device)
        if self.adapter is not None:
            self.adapter.eval()
        if not trained and self.cfg.variant == "lora":
            self.unet.disable_adapters()
        total = 0.0
        for i in range(0, n, self.cfg.micro_batch):
            sl = slice(i, i + self.cfg.micro_batch)
            total += self._loss(self.val_lat[sl], self.val_caps[sl], gen, steps[sl], trained).item() * len(steps[sl])
        if not trained and self.cfg.variant == "lora":
            self.unet.enable_adapters()
        if self.adapter is not None:
            self.adapter.train()
        return total / n

    @torch.no_grad()
    def save_samples(self, prompts, seeds):
        if self.sampler is None:
            self.sampler = LatentDiffusion(device=self.device, dtype=torch.float16, unet=self.unet,
                                           vae=load_vae(SD_MODEL, self.device, torch.float16))
        if self.adapter is not None:
            self.adapter.eval()
        with torch.autocast("cuda", dtype=torch.float16):
            cond = self.condition(prompts).half()
            null = self.condition([""]).half()
            images = self.sampler.generate(cond, null, "dpmpp_2m", 25, 7.5, seeds=seeds)
        if self.adapter is not None:
            self.adapter.train()
        for k, img in enumerate(images):
            to_pil(img).save(self.out / "samples" / f"step{self.step:05d}_{k}.jpg", quality=95)
        return images

    def train(self, sample_prompts, sample_seeds):
        cfg = self.cfg
        log_path, val_path = self.out / "train_log.csv", self.out / "val_log.csv"
        new_log = not log_path.exists()
        log_f = open(log_path, "a", newline="")
        val_f = open(val_path, "a", newline="")
        log, val = csv.writer(log_f), csv.writer(val_f)
        if new_log:
            log.writerow(["step", "epoch", "loss", "lr", "grad_norm", "sec_per_step", "gpu_mem_gb"])
            ref = self.val_loss(trained=False)
            val.writerow(["step", "val_loss", "reference_loss"])
            val.writerow([0, round(self.val_loss(), 6), round(ref, 6)])
            self.save_samples(sample_prompts, sample_seeds)
        else:
            ref = None
        if ref is None:
            with open(val_path) as f:
                ref = float(list(csv.DictReader(f))[0]["reference_loss"])
        print(f"{cfg.variant}: {self.n_params / 1e6:.2f}M trainable parameters, reference loss {ref:.4f}")
        info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "trainable_params": self.n_params,
                "reference_loss": ref, "micro_batch": cfg.micro_batch, "resumed_at": self.step}
        with open(self.out / "run_info.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")

        accum = cfg.batch_size // cfg.micro_batch
        losses, times = [], []
        if self.adapter is not None:
            self.adapter.train()
        torch.cuda.reset_peak_memory_stats()
        while self.step < cfg.steps:
            start = time.time()
            step_loss = 0.0
            for _ in range(accum):
                idx = self._next_indices(cfg.micro_batch)
                caps = [self._caption(i) for i in idx]
                ix = torch.tensor(idx, device=self.device)
                eps = torch.randn(self.mean[ix].shape, generator=self.gen, device=self.device)
                latents = (self.mean[ix].float() + self.std[ix].float() * eps) * self.sf
                loss = self._loss(latents, caps, self.gen) / accum
                self.scaler.scale(loss).backward()
                step_loss += loss.item()
            self.scaler.unscale_(self.opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip).item()
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            self.lr_sched.step()
            self.step += 1
            losses.append(step_loss)
            times.append(time.time() - start)

            if self.step % cfg.log_every == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30
                log.writerow([self.step, self.epoch, round(sum(losses) / len(losses), 6),
                              f"{self.lr_sched.get_last_lr()[0]:.3g}", round(grad_norm, 4),
                              round(sum(times) / len(times), 3), round(mem, 2)])
                log_f.flush()
                eta = (cfg.steps - self.step) * sum(times) / len(times) / 60
                print(f"step {self.step}/{cfg.steps} loss {sum(losses) / len(losses):.4f} eta {eta:.0f} min")
                losses, times = [], []
            if self.step % cfg.val_every == 0 or self.step == cfg.steps:
                val.writerow([self.step, round(self.val_loss(), 6), round(ref, 6)])
                val_f.flush()
            if self.step % cfg.sample_every == 0 or self.step == cfg.steps:
                self.save_samples(sample_prompts, sample_seeds)
            if self.step % cfg.ckpt_every == 0 or self.step == cfg.steps:
                self._save()

        log_f.close()
        val_f.close()
        torch.save({"variant": cfg.variant, "config": asdict(cfg), "step": self.step,
                    "weights": self.trainable_state()}, self.out / "final.pt")
        return self.out
