import numpy as np
import torch
from tqdm import tqdm
from typing import List, Tuple

from detector import WatermarkDetector
from watermarking import embed_watermark_frames, detect_watermark_frames, WatermarkParams
from video_ops.synthetic import generate_synthetic_video
from attacks.basic import crop_frames, compress_frames, change_fps_frames


def eval_pipeline(num_videos: int = 50) -> Tuple[float, float]:
	"""Return (TPR, FPR) under a fixed attack pipeline.
	Positive = watermarked, Negative = unwatermarked.
	"""
	params = WatermarkParams(key=2025, alpha=10.0, block=8, channel=1, bits=64)
	rng = np.random.default_rng(0)
	model = WatermarkDetector(num_bits=params.bits)
	model.eval()

	def process(frames: List[np.ndarray], fps: float) -> Tuple[List[np.ndarray], float]:
		c = crop_frames(frames, top=8, left=8, height=208, width=208)
		comp = compress_frames(c, quality=20)
		cfps = change_fps_frames(comp, input_fps=fps, target_fps=fps)
		return cfps, fps

	# Threshold using detector scores per bit
	thresh = 0.0
	TP, FN, FP, TN = 0, 0, 0, 0
	for i in tqdm(range(num_videos), desc="Eval"):
		frames, fps = generate_synthetic_video(frames=24, resolution=(224, 224), fps=24.0, seed=i)
		# Positive sample
		bits = rng.integers(0, 2, size=params.bits, dtype=np.int8)
		wm = embed_watermark_frames(frames, bits, params)
		attacked, afps = process(wm, fps)
		# Use simple DCT detector for baseline
		scores = detect_watermark_frames(attacked, params)
		pred = (scores.mean() > thresh)
		if pred:
			TP += 1
		else:
			FN += 1
		# Negative sample
		attacked_n, _ = process(frames, fps)
		scores_n = detect_watermark_frames(attacked_n, params)
		pred_n = (scores_n.mean() > thresh)
		if pred_n:
			FP += 1
		else:
			TN += 1

	TPR = TP / max(1, (TP + FN))
	FPR = FP / max(1, (FP + TN))
	return TPR, FPR


if __name__ == "__main__":
	TPR, FPR = eval_pipeline(10)
	print(f"TPR: {TPR:.3f}, FPR: {FPR:.3f}")


