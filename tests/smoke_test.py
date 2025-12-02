import numpy as np
from video_ops import generate_synthetic_video
from watermarking import embed_watermark_frames, detect_watermark_frames, WatermarkParams
from attacks import crop_frames, compress_frames, change_fps_frames


def main() -> None:
	# Generate synthetic video
	frames, fps = generate_synthetic_video(frames=32, resolution=(224, 224), fps=24.0, seed=42)

	# Create random message
	params = WatermarkParams(key=2025, alpha=12.0, block=8, channel=1, bits=64)
	rng = np.random.default_rng(2025)
	message = rng.integers(0, 2, size=params.bits, dtype=np.int8)

	# Embed
	wm_frames = embed_watermark_frames(frames, message, params)

	# Attacks
	cropped = crop_frames(wm_frames, top=8, left=8, height=208, width=208)
	compressed = compress_frames(cropped, quality=15)
	changed_fps = change_fps_frames(compressed, input_fps=fps, target_fps=fps)

	# Detect
	scores = detect_watermark_frames(changed_fps, params)
	pred_bits = (scores >= 0).astype(np.int32)
	bit_acc = float((pred_bits == message).mean())
	print(f"Frames in/out: {len(frames)} -> {len(changed_fps)}, fps: {fps}")
	print(f"Detection bit accuracy after attacks: {bit_acc:.3f}")
	# Simple smoke threshold; should be noticeably above chance (0.5)
	assert bit_acc > 0.6, "Bit accuracy too low in smoke test"


if __name__ == "__main__":
	main()


