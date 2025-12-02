try:
	import torch  # type: ignore[import]
	import torch.nn.functional as F  # type: ignore[import]
except Exception:  # type: ignore
	# Provide minimal fallbacks for static analysis; runtime requires torch
	torch = None  # type: ignore
	F = None  # type: ignore


def differentiable_crop(x: torch.Tensor, top: int, left: int, height: int, width: int) -> torch.Tensor:
	"""Crop RGB tensors; pads if out-of-bounds. x: (N, C, H, W) in [0,1]."""
	N, C, H, W = x.shape
	t, l = max(0, top), max(0, left)
	b, r = min(H, top + height), min(W, left + width)
	patch = x[:, :, t:b, l:r]
	if patch.shape[-2] != height or patch.shape[-1] != width:
		pad_h = height - patch.shape[-2]
		pad_w = width - patch.shape[-1]
		patch = F.pad(patch, (0, max(0, pad_w), 0, max(0, pad_h)))
	return patch


def differentiable_resize(x: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
	return F.interpolate(x, size=size_hw, mode='bilinear', align_corners=False)


def differentiable_fps_resample(frames: torch.Tensor, input_fps: float, target_fps: float) -> torch.Tensor:
	"""Temporal resampling by linear interpolation over frame index.
	frames: (T, C, H, W) in [0,1]
	"""
	T = frames.shape[0]
	if target_fps == input_fps or T <= 1:
		return frames
	ratio = target_fps / input_fps
	new_T = max(1, int(round(T * ratio)))
	grid = torch.linspace(0, T - 1, new_T, device=frames.device)
	low = grid.floor().long().clamp(0, T - 1)
	high = (low + 1).clamp(0, T - 1)
	alpha = (grid - low.float()).view(-1, 1, 1, 1)
	return (1 - alpha) * frames[low] + alpha * frames[high]



def differentiable_jpeg_approx(x: torch.Tensor, q: float = 0.7) -> torch.Tensor:
	"""Simple JPEG approximation: downscale-upscale + additive noise.
	q in (0,1], lower = stronger compression.
	"""
	scale = max(0.3, min(1.0, q))
	N, C, H, W = x.shape
	new_h = max(8, int(H * scale))
	new_w = max(8, int(W * scale))
	y = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
	y = F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)
	noise_std = (1 - scale) * 0.02
	if noise_std > 0:
		y = torch.clamp(y + torch.randn_like(y) * noise_std, 0.0, 1.0)
	return y


def differentiable_temporal_crop(frames: torch.Tensor, keep_ratio: float = 0.8) -> torch.Tensor:
	"""Random temporal crop keeping a fraction of frames, pads/tiles to original length.
	frames: (T, C, H, W)
	"""
	T = frames.shape[0]
	keep = max(1, int(T * max(0.5, min(1.0, keep_ratio))))
	if keep >= T:
		return frames
	start = torch.randint(0, T - keep + 1, (1,), device=frames.device).item()
	crop = frames[start:start + keep]
	# Repeat to match original length
	reps = (T + keep - 1) // keep
	out = crop.repeat(reps, 1, 1, 1)[:T]
	return out


def differentiable_time_warp(frames: torch.Tensor, warp_strength: float = 0.2) -> torch.Tensor:
	"""Sinusoidal time-warp: non-uniform resampling over time.
	frames: (T, C, H, W)
	"""
	T = frames.shape[0]
	if T <= 1 or warp_strength <= 0:
		return frames
	t = torch.linspace(0, 1, T, device=frames.device)
	# Warp grid in [0, T-1]
	grid = t + warp_strength * torch.sin(2 * torch.pi * t)
	grid = (grid - grid.min()) / (grid.max().clamp(min=1e-6)) * (T - 1)
	low = grid.floor().long().clamp(0, T - 1)
	high = (low + 1).clamp(0, T - 1)
	alpha = (grid - low.float()).view(-1, 1, 1, 1)
	return (1 - alpha) * frames[low] + alpha * frames[high]


