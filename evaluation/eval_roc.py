import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, auc

from watermarking import embed_watermark_frames, detect_watermark_frames, WatermarkParams
from video_ops.io import read_video_frames


def main() -> None:
	parser = argparse.ArgumentParser(description="Compute ROC/PR and calibrate threshold for watermark detection")
	parser.add_argument('--manifest', type=Path, required=True, help="Path to manifest.json")
	parser.add_argument('--bits', type=int, default=64)
	parser.add_argument('--alpha', type=float, default=12.0)
	parser.add_argument('--key', type=int, default=2025)
	parser.add_argument('--threshold', type=float, default=None)
	args = parser.parse_args()

	with open(args.manifest) as f:
		manifest = json.load(f)

	params = WatermarkParams(key=args.key, alpha=args.alpha, block=8, channel=1, bits=args.bits)
	rng = np.random.default_rng(args.key)
	message = rng.integers(0, 2, size=params.bits, dtype=np.int8)

	all_scores = []
	all_labels = []
	root = args.manifest.parent
	for item in manifest['videos']:
		p = Path(item['path'])
		candidates = []
		if not p.is_absolute():
			candidates.append(root / p)
		candidates.append(p)
		vid_path = None
		for cand in candidates:
			if cand.exists():
				vid_path = cand
				break
		if vid_path is None:
			print(f"Skipping missing video: {p}")
			continue
		frames, fps = read_video_frames(str(vid_path))
		wm = embed_watermark_frames(frames, message, params)
		s = detect_watermark_frames(wm, params)
		all_scores.append(s)
		all_labels.append(message)

	scores = np.concatenate(all_scores).astype(np.float32)
	labels = np.concatenate(all_labels).astype(np.int32)

	fpr, tpr, roc_th = roc_curve(labels, scores)
	prec, rec, pr_th = precision_recall_curve(labels, scores)
	roc_auc = auc(fpr, tpr)
	ap_auc = auc(rec, prec)

	if args.threshold is None:
		j = tpr - fpr
		best_idx = int(j.argmax())
		thr = float(roc_th[best_idx])
	else:
		thr = float(args.threshold)

	preds = (scores >= thr).astype(np.int32)
	bit_acc = float((preds == labels).mean())

	print(f"ROC-AUC: {roc_auc:.3f}  AP: {ap_auc:.3f}  Thr: {thr:.3f}  BitAcc: {bit_acc:.3f}")


if __name__ == '__main__':
	main()


