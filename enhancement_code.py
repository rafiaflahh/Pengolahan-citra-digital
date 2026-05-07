import math
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from PIL import Image, ImageDraw, ImageFont

INPUT_PATH = Path("/mnt/data/24d7efa6-1d1c-4ce2-8408-4931d8c4b597.png")
OUTPUT_DIR = Path("/mnt/data/enhancement_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

X_NOISY = (30, 306)
X_REF = (314, 590)
Y_IMG1 = (38, 329)
Y_IMG2 = (331, 650)


def crop_pairs(img_bgr):
    noisy1 = img_bgr[Y_IMG1[0]:Y_IMG1[1], X_NOISY[0]:X_NOISY[1]]
    ref1 = img_bgr[Y_IMG1[0]:Y_IMG1[1], X_REF[0]:X_REF[1]]
    noisy2 = img_bgr[Y_IMG2[0]:Y_IMG2[1], X_NOISY[0]:X_NOISY[1]]
    ref2 = img_bgr[Y_IMG2[0]:Y_IMG2[1], X_REF[0]:X_REF[1]]
    return noisy1, ref1, noisy2, ref2


def enhance_image1_linear_contrast(noisy_bgr, alpha=0.90, beta=-15):
    return np.clip(noisy_bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def enhance_image2_median(noisy_bgr, kernel_size=7):
    gray = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, kernel_size)
    return denoised


def compute_metrics(result, reference):
    if result.ndim == 3 and reference.ndim == 3:
        channel_axis = 2
    else:
        channel_axis = None
    result_f = result.astype(np.float64)
    reference_f = reference.astype(np.float64)
    err = reference_f - result_f
    mse = float(np.mean(err ** 2))
    snr = float(10 * math.log10(np.sum(reference_f ** 2) / (np.sum(err ** 2) + 1e-12)))
    psnr = float(20 * math.log10(255.0 / math.sqrt(mse))) if mse > 0 else float("inf")
    if channel_axis is None:
        ssim_value = float(ssim(reference, result, data_range=255))
    else:
        ssim_value = float(ssim(reference, result, channel_axis=2, data_range=255))
    return {"MSE": mse, "SNR_dB": snr, "PSNR_dB": psnr, "SSIM": ssim_value}


def save_comparison(noisy1, enhanced1, ref1, noisy2_gray, enhanced2, ref2_gray):
    panels = []
    for arr in [noisy1, enhanced1, ref1]:
        panels.append(Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)))
    for arr in [noisy2_gray, enhanced2, ref2_gray]:
        panels.append(Image.fromarray(arr).convert("RGB"))

    labels = ["Noisy 1", "Enhanced 1", "Reference 1", "Noisy 2", "Enhanced 2", "Reference 2"]
    w, h = panels[0].size
    w2, h2 = panels[3].size
    cell_w = max(w, w2)
    cell_h = max(h, h2)
    pad = 12
    title_h = 28
    canvas = Image.new("RGB", (3 * cell_w + 4 * pad, 2 * (cell_h + title_h) + 3 * pad), "white")
    draw = ImageDraw.Draw(canvas)

    for idx, panel in enumerate(panels):
        row = idx // 3
        col = idx % 3
        x = pad + col * (cell_w + pad)
        y = pad + row * (cell_h + title_h + pad)
        draw.text((x, y), labels[idx], fill=(0, 0, 0))
        canvas.paste(panel, (x, y + title_h))

    output_path = OUTPUT_DIR / "comparison_noisy_enhanced_reference.png"
    canvas.save(output_path)
    return output_path


def main():
    img_bgr = cv2.imread(str(INPUT_PATH))
    if img_bgr is None:
        raise FileNotFoundError(f"Input tidak ditemukan: {INPUT_PATH}")

    noisy1, ref1, noisy2, ref2 = crop_pairs(img_bgr)
    enhanced1 = enhance_image1_linear_contrast(noisy1)

    noisy2_gray = cv2.cvtColor(noisy2, cv2.COLOR_BGR2GRAY)
    ref2_gray = cv2.cvtColor(ref2, cv2.COLOR_BGR2GRAY)
    enhanced2 = enhance_image2_median(noisy2, kernel_size=7)

    results = {
        "Citra 1 - Noisy": compute_metrics(noisy1, ref1),
        "Citra 1 - Enhanced": compute_metrics(enhanced1, ref1),
        "Citra 2 - Noisy": compute_metrics(noisy2_gray, ref2_gray),
        "Citra 2 - Enhanced": compute_metrics(enhanced2, ref2_gray),
    }

    cv2.imwrite(str(OUTPUT_DIR / "image1_noisy.png"), noisy1)
    cv2.imwrite(str(OUTPUT_DIR / "image1_enhanced.png"), enhanced1)
    cv2.imwrite(str(OUTPUT_DIR / "image1_reference.png"), ref1)
    cv2.imwrite(str(OUTPUT_DIR / "image2_noisy_gray.png"), noisy2_gray)
    cv2.imwrite(str(OUTPUT_DIR / "image2_enhanced.png"), enhanced2)
    cv2.imwrite(str(OUTPUT_DIR / "image2_reference_gray.png"), ref2_gray)
    comparison = save_comparison(noisy1, enhanced1, ref1, noisy2_gray, enhanced2, ref2_gray)

    print("Hasil evaluasi:")
    for name, metric in results.items():
        print(name)
        for key, value in metric.items():
            print(f"  {key}: {value:.4f}")
    print(f"\nGambar perbandingan tersimpan di: {comparison}")


if __name__ == "__main__":
    main()
