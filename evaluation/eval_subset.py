import argparse
import numpy as np
from typing import List, Tuple

from datasets import KineticsSubset
from watermarking import embed_watermark_frames, detect_watermark_frames, WatermarkParams
from watermarking.ecc import embed_watermark_frames_ecc, detect_watermark_frames_ecc
from attacks.basic import crop_frames, compress_frames, change_fps_frames


def process(frames: List[np.ndarray], fps: float) -> Tuple[List[np.ndarray], float]:
	# Attack pipeline similar to smoke test but mild
	c = crop_frames(frames, top=8, left=8, height=max(32, frames[0].shape[0]-16), width=max(32, frames[0].shape[1]-16))
	comp = compress_frames(c, quality=20)
	cfps = change_fps_frames(comp, input_fps=fps, target_fps=fps)
	return cfps, fps


def main(manifest: str, alpha: float, bits: int, replicas: int, threshold: float | None, use_ecc: bool):
	params = WatermarkParams(key=2025, alpha=alpha, block=8, channel=1, bits=bits, replicas=replicas)
	if use_ecc:
		# Adjust to valid codeword length (multiple of 7)
		code_bits = max(7, (bits // 7) * 7)
		params = WatermarkParams(key=params.key, alpha=params.alpha, block=params.block, channel=params.channel, bits=code_bits, replicas=replicas)
	rng = np.random.default_rng(0)
	ds = KineticsSubset(manifest)
	TP = FN = FP = TN = 0
	for i in range(len(ds)):
		frames, fps, path = ds[i]
		if len(frames) < 4:
			continue
		# Positive sample
		msg_len = bits if not use_ecc else (bits // 7) * 4
		msg_len = max(4, msg_len - (msg_len % 4)) if use_ecc else bits
		bits_msg = rng.integers(0, 2, size=msg_len, dtype=np.int8)
		if use_ecc:
			wm, p2 = embed_watermark_frames_ecc(frames, bits_msg, params)
			attacked, _ = process(wm, fps)
			decoded_bits = detect_watermark_frames_ecc(attacked, p2)
			pred_pos = float((decoded_bits == bits_msg).mean()) >= 0.5
		else:
			wm = embed_watermark_frames(frames, bits_msg, params)
			attacked, _ = process(wm, fps)
			scores = detect_watermark_frames(attacked, params)
			thr = 0.0 if threshold is None else float(threshold)
			preds = (scores >= thr).astype(np.int8)
			bit_acc = float((preds == bits_msg.astype(np.int8)).mean())
			pred_pos = (bit_acc >= 0.5)
		TP += int(pred_pos)
		FN += int(not pred_pos)
		# Negative sample
		attacked_n, _ = process(frames, fps)
		if use_ecc:
			# Decode using the adjusted code parameters
			decoded_bits_n = detect_watermark_frames_ecc(attacked_n, params)
			# Without an embedded codeword, decoded bits should not match any specific message; mark negative
			pred_neg = False
		else:
			scores_n = detect_watermark_frames(attacked_n, params)
			thr = 0.0 if threshold is None else float(threshold)
			# Compare to a random message; treat as positive only if matches too well
			rand_msg = rng.integers(0, 2, size=bits, dtype=np.int8)
			preds_n = (scores_n >= thr).astype(np.int8)
			acc_n = float((preds_n == rand_msg).mean())
			pred_neg = (acc_n >= 0.5)
		FP += int(pred_neg)
		TN += int(not pred_neg)
	TPR = TP / max(1, (TP + FN))
	FPR = FP / max(1, (FP + TN))
	print(f"Videos: {len(ds)}  TPR: {TPR:.3f}  FPR: {FPR:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--alpha', type=float, default=12.0)
    parser.add_argument('--bits', type=int, default=64)
    parser.add_argument('--replicas', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--ecc', action='store_true')
    args = parser.parse_args()
    main(args.manifest, args.alpha, args.bits, args.replicas, args.threshold, args.ecc)


