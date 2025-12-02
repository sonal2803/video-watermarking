import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import Tuple

from detector import WatermarkDetector
from watermarking import embed_watermark_frames, WatermarkParams
from video_ops.synthetic import generate_synthetic_video
from attacks.diff import (
    differentiable_crop,
    differentiable_resize,
    differentiable_fps_resample,
    differentiable_jpeg_approx,
    differentiable_temporal_crop,
    differentiable_time_warp,
)


class SyntheticVideoDataset(Dataset):
	def __init__(self, num_samples: int = 200, frames: int = 16, size: Tuple[int, int] = (224, 224)):
		self.num_samples = num_samples
		self.frames = frames
		self.size = size

	def __len__(self):
		return self.num_samples

	def __getitem__(self, idx: int):
		video, fps = generate_synthetic_video(frames=self.frames, resolution=self.size, fps=24.0, seed=idx)
		return video, fps


def frames_to_tensor(frames):
	import numpy as np
	arr = (np.stack(frames).astype('float32') / 255.0)
	# (T, H, W, C) -> (T, C, H, W)
	arr = arr.transpose(0, 3, 1, 2)
	return torch.from_numpy(arr)


def tensor_to_frames(x):
	import numpy as np
	x = (x.clamp(0, 1) * 255.0).byte()
	arr = x.cpu().numpy().transpose(0, 2, 3, 1)
	return [arr[i] for i in range(arr.shape[0])]


def train_epoch(model: WatermarkDetector, num_steps: int, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
	model.train()
	opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
	params = WatermarkParams(key=2025, alpha=10.0, block=8, channel=1, bits=64)

	for step in range(num_steps):
		# Generate synthetic video directly
		video, fps = generate_synthetic_video(frames=16, resolution=(224, 224), fps=24.0, seed=step)
		# Sample message
		bits = torch.randint(0, 2, (params.bits,), dtype=torch.int64)
		# Embed watermark
		wm_frames = embed_watermark_frames(video, bits.numpy(), params)
		x = frames_to_tensor(wm_frames).to(device)
		# Curriculum adversarial augmentations with mixing (increase strength over steps)
		progress = (step + 1) / num_steps
		attack_prob = 0.5 + 0.4 * progress  # from 0.5 -> 0.9 over training
		use_attack = torch.rand(1).item() < attack_prob
		if use_attack:
			# Resize no-op (placeholder for potential scale jitter)
			x = differentiable_resize(x, (x.shape[-2], x.shape[-1]))
			x = x.unsqueeze(0)  # (1, T, C, H, W)
			# Random crop per batch (grows from 4px to 16px)
			T, C, H, W = x.shape[1:]
			x_flat = x.view(T, C, H, W)
			crop_px = int(4 + progress * 12)
			x_c = differentiable_crop(x_flat, top=crop_px, left=crop_px, height=H - 2 * crop_px, width=W - 2 * crop_px)
			# JPEG quality ramps from 0.9 -> 0.4
			q = 0.9 - 0.5 * progress
			x_c = differentiable_jpeg_approx(x_c, q=max(0.3, q))
			# Temporal edits: crop and warp strength increase with progress
			keep_ratio = 0.9 - 0.3 * progress
			x_tc = differentiable_temporal_crop(x_c, keep_ratio=keep_ratio)
			x_tw = differentiable_time_warp(x_tc, warp_strength=0.25 * progress)
			# Temporal resample (mild jitter)
			jitter = 1.0 + (0.2 * progress) * (torch.rand(1).item() * 2 - 1)
			x_t = differentiable_fps_resample(x_tw, input_fps=fps, target_fps=fps * jitter)
		else:
			# Keep clean
			x_t = x
		# Predict video logits with temporal model
		pred = model(x_t.unsqueeze(0))  # model expects (N,T,C,H,W)
		target = bits.float().unsqueeze(0)
		# BCEWithLogits for bitwise targets
		loss = F.binary_cross_entropy_with_logits(pred, target)
		opt.zero_grad()
		loss.backward()
		opt.step()


def quick_train(num_steps: int = 50):
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	model = WatermarkDetector(num_bits=64).to(device)
	train_epoch(model, num_steps, device=device)
	return model


if __name__ == "__main__":
	quick_train(20)
	print("Adversarial training step completed.")


