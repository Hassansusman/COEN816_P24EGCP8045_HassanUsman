import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import csv
from datetime import datetime

from scipy.signal import convolve2d
from scipy.ndimage import gaussian_filter

from numpy.fft import fft2, fftshift, ifft2, ifftshift

import imageio

from skimage.feature import graycomatrix, graycoprops
from skimage import data


# ==========================
# Project Paths
# ==========================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.join(ROOT, "data", "base")
CORRUPTED_DIR = os.path.join(ROOT, "data", "corrupted")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
LOGS_DIR = os.path.join(ROOT, "logs")

for d in [BASE_DIR, CORRUPTED_DIR, OUTPUTS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)
# ==========================
# Logging Setup
# ==========================

LOG_FILE = os.path.join(LOGS_DIR, "experiment_log.csv")

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp",
            "Image",
            "Mean",
            "Variance",
            "GlobalEnhancement",
            "LocalEnhancement",
            "GaussianSigma",
            "MedianKernel",
            "Restoration",
            "Contrast",
            "Energy",
            "Homogeneity",
            "Correlation"
        ])


# ==========================
# Student Seed
# ==========================
SEED = 248045
np.random.seed(SEED)

S1 = 8
S2 = 5
S3 = 10

print("Project folders ready")
print("Seed loaded:", SEED)

# ==============================
# DATASET GENERATION & CORRUPTION
# ==============================

import imageio
from scipy.ndimage import gaussian_filter
from numpy.fft import fft2, fftshift, ifft2, ifftshift


def generate_base_images():
    print("Generating base images...")

    from skimage import data

    base_images = [
        data.camera(),
        data.coins(),
        data.moon(),
        data.page(),
        data.clock(),
        data.astronaut()[:, :, 0]
    ]

    resized = []

    for img in base_images:
        img = cv2.resize(img, (512, 512))
        resized.append(img)

    for i, img in enumerate(resized, 1):
        path = os.path.join(BASE_DIR, f"base_{i}.png")
        cv2.imwrite(path, img)

    print("Base images saved.")


def add_spatial_noise(img, S2, i, S3):
    h, w = img.shape

    x = np.arange(w)
    X = np.tile(x, (h, 1))

    f = (i + S3) / 50
    phi = (i * np.pi) / 6

    sigma = S2 * (0.5 + 0.5 * np.sin(2 * np.pi * f * X + phi))

    noise = np.random.normal(0, sigma)

    noisy = img + noise

    return np.clip(noisy, 0, 255)


def apply_motion_blur(img, L, theta):

    kernel = np.zeros((L, L))
    kernel[L // 2, :] = np.ones(L)

    M = cv2.getRotationMatrix2D((L / 2, L / 2), theta, 1)
    kernel = cv2.warpAffine(kernel, M, (L, L))

    kernel = kernel / np.sum(kernel)

    blurred = cv2.filter2D(img, -1, kernel)

    return blurred


def apply_frequency_interference(img, seed, i):

    F = fftshift(fft2(img))

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2

    u0 = ((seed + i) % 16) - 8
    amp = np.random.randint(2, 9)

    F[crow + u0, ccol] += amp * 1j
    F[crow - u0, ccol] -= amp * 1j

    img_back = np.abs(ifft2(ifftshift(F)))

    return np.clip(img_back, 0, 255)


def corrupt_images():

    print("Corrupting images...")

    files = sorted(os.listdir(BASE_DIR))

    for i, file in enumerate(files, 1):

        path = os.path.join(BASE_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # 1. Noise
        noisy = add_spatial_noise(img, S2, i, S3)

        # 2. Motion Blur
        L = S1 + (i % 3)
        theta = (SEED % 180) + 7 * i

        blurred = apply_motion_blur(noisy, L, theta)

        # 3. JPEG Compression
        Q = 40 + 5 * S3 + (3 * i % 10)

        temp_path = os.path.join(CORRUPTED_DIR, "temp.jpg")

        cv2.imwrite(
            temp_path,
            blurred,
            [cv2.IMWRITE_JPEG_QUALITY, Q]
        )

        jpeg = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)

        # 4. Frequency Interference
        final = apply_frequency_interference(jpeg, SEED, i)

        final = np.uint8(final)

        out_path = os.path.join(CORRUPTED_DIR, f"corrupt_{i}.png")

        cv2.imwrite(out_path, final)

        print(f"Corrupted image {i} saved.")


def run_dataset_generation():

    generate_base_images()
    corrupt_images()


# Run dataset generation
run_dataset_generation()

# ==============================
# STAGE B: Histogram Enhancement
# ==============================

def manual_hist_equalization(img):

    hist = np.zeros(256)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            hist[img[i, j]] += 1

    pdf = hist / np.sum(hist)

    cdf = np.cumsum(pdf)

    transform = np.round(255 * cdf).astype(np.uint8)

    equalized = transform[img]

    return equalized, hist, cdf, transform


def local_contrast_enhancement(img, window=7):

    pad = window // 2
    padded = np.pad(img, pad, mode='reflect')

    enhanced = np.zeros_like(img, dtype=np.float32)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):

            local = padded[i:i+window, j:j+window]

            mean = np.mean(local)
            std = np.std(local)

            if std < 1:
                std = 1

            enhanced[i, j] = (img[i, j] - mean) / std * 40 + mean

    enhanced = np.clip(enhanced, 0, 255)

    return enhanced.astype(np.uint8)


def run_stage_b():

    print("\nRunning Stage B...")

    stageB_dir = os.path.join(OUTPUTS_DIR, "stageB")
    os.makedirs(stageB_dir, exist_ok=True)

    files = sorted(os.listdir(CORRUPTED_DIR))

    for i, file in enumerate(files, 1):

        path = os.path.join(CORRUPTED_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        # Global Enhancement
        eq_img, hist, cdf, transform = manual_hist_equalization(img)

        # Local Enhancement
        local_img = local_contrast_enhancement(img)

        # Save images
        cv2.imwrite(
            os.path.join(stageB_dir, f"global_eq_{i}.png"),
            eq_img
        )

        cv2.imwrite(
            os.path.join(stageB_dir, f"local_enh_{i}.png"),
            local_img
        )

        # Save mapping for report
        map_file = os.path.join(stageB_dir, f"mapping_{i}.txt")

        with open(map_file, "w") as f:

            f.write("GrayLevel -> NewLevel\n")

            for g in range(256):
                f.write(f"{g} -> {transform[g]}\n")

        print(f"Stage B processed image {i}")

    print("Stage B completed.")


# Run Stage B
run_stage_b()

# ==============================
# STAGE C: Spatial Filtering
# ==============================

def gaussian_kernel_1d(size=7, sigma=1.5):

    ax = np.arange(-size//2 + 1., size//2 + 1.)
    kernel = np.exp(-0.5 * (ax / sigma) ** 2)

    return kernel / np.sum(kernel)


def separable_gaussian_filter(img, size=7, sigma=1.5):

    kernel = gaussian_kernel_1d(size, sigma)

    # Horizontal
    temp = cv2.filter2D(img, -1, kernel.reshape(1, -1))

    # Vertical
    smooth = cv2.filter2D(temp, -1, kernel.reshape(-1, 1))

    return smooth


def median_filter_manual(img, k=5):

    pad = k // 2
    padded = np.pad(img, pad, mode='reflect')

    output = np.zeros_like(img)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):

            window = padded[i:i+k, j:j+k]
            output[i, j] = np.median(window)

    return output


def inverse_filter(img, L=15, theta=0):

    psf = np.zeros((L, L))
    psf[L//2, :] = 1
    psf = psf / np.sum(psf)

    H = fft2(psf, s=img.shape)
    G = fft2(img)

    eps = 1e-3
    F_hat = G / (H + eps)

    restored = np.abs(ifft2(F_hat))

    return np.clip(restored, 0, 255)


def run_stage_c():

    print("\nRunning Stage C...")

    stageC_dir = os.path.join(OUTPUTS_DIR, "stageC")
    os.makedirs(stageC_dir, exist_ok=True)

    files = sorted(os.listdir(CORRUPTED_DIR))

    for i, file in enumerate(files, 1):

        path = os.path.join(CORRUPTED_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        # Gaussian Smoothing
        gauss = separable_gaussian_filter(img)

        # Median Filter
        median = median_filter_manual(img)

        # Restoration
        restored = inverse_filter(img)

        # Save outputs
        cv2.imwrite(
            os.path.join(stageC_dir, f"gaussian_{i}.png"),
            gauss
        )

        cv2.imwrite(
            os.path.join(stageC_dir, f"median_{i}.png"),
            median
        )

        cv2.imwrite(
            os.path.join(stageC_dir, f"restored_{i}.png"),
            restored
        )

        print(f"Stage C processed image {i}")

    print("Stage C completed.")


# Run Stage C
run_stage_c()

# ==============================
# STAGE D: Feature Extraction
# ==============================

from skimage.feature import graycomatrix, graycoprops


def extract_features(img):

    features = {}

    # Basic statistics
    features["mean"] = np.mean(img)
    features["std"] = np.std(img)
    features["min"] = np.min(img)
    features["max"] = np.max(img)

    # Edges
    edges = cv2.Canny(img, 80, 160)

    # Gradients
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    grad_mag = np.sqrt(gx**2 + gy**2)

    # Texture (GLCM)
    glcm = graycomatrix(
        img,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    features["contrast"] = graycoprops(glcm, 'contrast')[0, 0]
    features["energy"] = graycoprops(glcm, 'energy')[0, 0]
    features["homogeneity"] = graycoprops(glcm, 'homogeneity')[0, 0]
    features["correlation"] = graycoprops(glcm, 'correlation')[0, 0]

    return features, edges, grad_mag


def run_stage_d():

    print("\nRunning Stage D...")

    stageD_dir = os.path.join(OUTPUTS_DIR, "stageD")
    os.makedirs(stageD_dir, exist_ok=True)

    results = []

    files = sorted(os.listdir(BASE_DIR))

    for i, file in enumerate(files, 1):

        path = os.path.join(BASE_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        features, edges, grad = extract_features(img)

        # Save images
        cv2.imwrite(
            os.path.join(stageD_dir, f"edges_{i}.png"),
            edges
        )

        grad_norm = cv2.normalize(
            grad, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        cv2.imwrite(
            os.path.join(stageD_dir, f"gradient_{i}.png"),
            grad_norm
        )

        # Save features
        features["image"] = file
        results.append(features)

        print(f"Stage D processed image {i}")

    df = pd.DataFrame(results)

    df.to_excel(
        os.path.join(stageD_dir, "stageD_features.xlsx"),
        index=False
    )

    print("Stage D completed.")


# Run Stage D
run_stage_d()

# ==============================
# STAGE A: Exploratory Analysis
# ==============================


def stage_a_analysis(image_path, output_dir, index):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Mean and Variance
    mean_val = np.mean(img)
    var_val = np.var(img)

    # Histogram
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])

    plt.figure()
    plt.plot(hist)
    plt.title(f"Histogram - Image {index}")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(output_dir, f"hist_{index}.png"))
    plt.close()

    # DFT
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1)

    plt.figure()
    plt.imshow(magnitude, cmap='gray')
    plt.title(f"DFT Magnitude - Image {index}")
    plt.colorbar()
    plt.savefig(os.path.join(output_dir, f"dft_{index}.png"))
    plt.close()

    return mean_val, var_val


def run_stage_a():
    print("\nRunning Stage A...")

    corrupted_dir = CORRUPTED_DIR
    stageA_dir = os.path.join(OUTPUTS_DIR, "stageA")

    os.makedirs(stageA_dir, exist_ok=True)

    results = []

    files = sorted(os.listdir(corrupted_dir))

    for i, file in enumerate(files, 1):
        path = os.path.join(corrupted_dir, file)

        mean_val, var_val = stage_a_analysis(
            path, stageA_dir, i
        )

        results.append([file, mean_val, var_val])

        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                file,
                f"{mean_val:.2f}",
                f"{var_val:.2f}",
                "Manual HE",
                "Local Contrast",
                "1.5",
                "5x5",
                "Inverse Filter",
                "N/A",
                "N/A",
                "N/A",
                "N/A"
            ])

        print(f"Image {i}: Mean={mean_val:.2f}, Variance={var_val:.2f}")

    # Save statistics
    stats_file = os.path.join(stageA_dir, "stageA_stats.csv")

    with open(stats_file, "w") as f:
        f.write("Image,Mean,Variance\n")

        for r in results:
            f.write(f"{r[0]},{r[1]},{r[2]}\n")

    print("Stage A completed. Results saved.")


# Call Stage A
run_stage_a()
