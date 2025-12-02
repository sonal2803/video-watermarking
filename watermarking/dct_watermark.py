from dataclasses import dataclass
import numpy as np
from typing import List, Tuple
from scipy.fftpack import dct, idct


def _dct2(block: np.ndarray) -> np.ndarray:
	return dct(dct(block.T, norm='ortho').T, norm='ortho')


def _idct2(block: np.ndarray) -> np.ndarray:
	return idct(idct(block.T, norm='ortho').T, norm='ortho')


@dataclass
class WatermarkParams:
	key: int = 12345
	alpha: float = 5.0  # embedding strength
	block: int = 8
	channel: int = 1  # 0=R,1=G,2=B
	bits: int = 128  # watermark length
	replicas: int = 1  # number of coefficient placements per bit (redundancy)


def _prng_indices(height: int, width: int, count: int, block: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
	# Choose pseudo-random block positions and coefficient indices (excluding DC)
	grid_h = max(1, height // block)
	grid_w = max(1, width // block)
	positions = rng.choice(grid_h * grid_w, size=count, replace=True)
	py = positions // grid_w
	px = positions % grid_w
	# choose mid-frequency coefficients in 8x8: avoid (0,0) and highest
	choices = []
	for u in range(block):
		for v in range(block):
			if u == 0 and v == 0:
				continue
			if 1 <= u + v <= (block - 1):
				choices.append((u, v))
	coef_idx = rng.choice(len(choices), size=count, replace=True)
	uv = np.array([choices[i] for i in coef_idx])
	return (py * block, px * block), uv


def embed_watermark_frames(frames: List[np.ndarray], message_bits: np.ndarray, params: WatermarkParams) -> List[np.ndarray]:
	"""Embed watermark bits into frames via 8x8 DCT in a selected channel.

	Args:
		frames: list of uint8 RGB frames
		message_bits: array of {0,1} of length params.bits
		params: hyperparameters

	Returns new list of frames with watermark embedded.
	"""
	if len(message_bits) != params.bits:
		raise ValueError("message_bits length must equal params.bits")
	rng = np.random.default_rng(params.key)
	output: List[np.ndarray] = []
	for frame in frames:
		img = frame.copy().astype(np.float32)
		channel = img[:, :, params.channel]
		h, w = channel.shape
		# Generate placements for all replicas across all bits for this frame deterministically
		total = params.bits * max(1, params.replicas)
		(y0, x0), uv = _prng_indices(h, w, total, params.block, rng)
		for i in range(params.bits):
			for r in range(max(1, params.replicas)):
				idx = i * max(1, params.replicas) + r
				ty, tx = int(y0[idx]), int(x0[idx])
				u, v = int(uv[idx, 0]), int(uv[idx, 1])
				block = channel[ty:ty+params.block, tx:tx+params.block]
				if block.shape[0] != params.block or block.shape[1] != params.block:
					continue
				B = _dct2(block)
				bit = 1 if message_bits[i] > 0 else -1
				B[u, v] = B[u, v] + params.alpha * bit
				channel[ty:ty+params.block, tx:tx+params.block] = _idct2(B)
		img[:, :, params.channel] = np.clip(channel, 0, 255)
		output.append(img.astype(np.uint8))
	return output


def detect_watermark_frames(frames: List[np.ndarray], params: WatermarkParams) -> np.ndarray:
	"""Extract soft decisions for watermark bits by correlating DCT coefficients.
	Returns signed scores for each bit; positive implies bit=1.
	"""
	rng = np.random.default_rng(params.key)
	acc = np.zeros(params.bits, dtype=np.float64)
	reps = max(1, params.replicas)
	for frame in frames:
		img = frame.astype(np.float32)
		channel = img[:, :, params.channel]
		h, w = channel.shape
		# Same deterministic placements as in embedding
		total = params.bits * reps
		(y0, x0), uv = _prng_indices(h, w, total, params.block, rng)
		for i in range(params.bits):
			for r in range(reps):
				idx = i * reps + r
				ty, tx = int(y0[idx]), int(x0[idx])
				u, v = int(uv[idx, 0]), int(uv[idx, 1])
				block = channel[ty:ty+params.block, tx:tx+params.block]
				if block.shape[0] != params.block or block.shape[1] != params.block:
					continue
				B = _dct2(block)
				acc[i] += B[u, v]
	# Normalize by frames and replicas
	acc = acc / max(1, (len(frames) * reps))
	return acc



