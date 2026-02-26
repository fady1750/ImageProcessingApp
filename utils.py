import numpy as np
import cv2

# ====================== RGB to Gray (pure NumPy) ======================
def rgb_to_gray(img):
    if len(img.shape) == 3:
        return np.dot(img[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
    return img

# ====================== 1. NOISE ======================
def add_gaussian_noise(img, sigma=25.0):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy

def add_uniform_noise(img, amp=50):
    noise = np.random.uniform(-amp, amp, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy

def add_salt_pepper_noise(img, prob=0.05):
    noisy = img.copy().astype(np.float32)
    salt = np.random.rand(*img.shape[:2]) < prob/2
    pepper = np.random.rand(*img.shape[:2]) < prob/2
    noisy[salt] = 255
    noisy[pepper] = 0
    return noisy.astype(np.uint8)

# ====================== Convolution (pure NumPy) ======================
def convolution2d(image, kernel):
    image = rgb_to_gray(image)
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh//2, kw//2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros((h, w), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            output[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    return np.clip(output, 0, 255).astype(np.uint8)

def create_gaussian_kernel(size=5, sigma=1.0):
    if sigma <= 0:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    ax = np.arange(-size//2 + 1., size//2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sigma))
    return kernel / np.sum(kernel)

# ====================== 2. SPATIAL LOW-PASS FILTERS ======================
def average_filter(img, ksize=5):
    kernel = np.ones((ksize, ksize), np.float32) / (ksize * ksize)
    return convolution2d(img, kernel)

def gaussian_filter(img, ksize=5, sigma=1.5):
    kernel = create_gaussian_kernel(ksize, sigma)
    return convolution2d(img, kernel)

def median_filter(img, ksize=5):
    img = rgb_to_gray(img)
    h, w = img.shape
    pad = ksize // 2
    padded = np.pad(img, pad, mode='constant')
    output = np.zeros((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            window = padded[i:i+ksize, j:j+ksize].flatten()
            output[i, j] = np.median(window)
    return output

# ====================== 9. FREQUENCY DOMAIN FILTERS (High & Low Pass) ======================
def low_pass_freq(img, cutoff=30):
    gray = rgb_to_gray(img) if len(img.shape) == 3 else img
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    rows, cols = gray.shape
    crow, ccol = rows//2, cols//2
    mask = np.zeros((rows, cols), np.float32)
    mask[crow-cutoff:crow+cutoff, ccol-cutoff:ccol+cutoff] = 1
    fshift = fshift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    return np.clip(img_back, 0, 255).astype(np.uint8)

def high_pass_freq(img, cutoff=30):
    gray = rgb_to_gray(img) if len(img.shape) == 3 else img
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    rows, cols = gray.shape
    crow, ccol = rows//2, cols//2
    mask = np.ones((rows, cols), np.float32)
    mask[crow-cutoff:crow+cutoff, ccol-cutoff:ccol+cutoff] = 0
    fshift = fshift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    return np.clip(img_back, 0, 255).astype(np.uint8)


# ====================== Histogram ======================
def compute_histogram(img):
    gray = rgb_to_gray(img)
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    return hist


# ====================== 3. EDGE DETECTION (from scratch except Canny) ======================
def sobel_x(img):
    kernel = np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], np.float32)
    return np.abs(convolution2d(img, kernel))

def sobel_y(img):
    kernel = np.array([[-1, -2, -1],
                       [ 0,  0,  0],
                       [ 1,  2,  1]], np.float32)
    return np.abs(convolution2d(img, kernel))

def sobel_combined(img):
    return np.clip((sobel_x(img) + sobel_y(img)) / 2, 0, 255).astype(np.uint8)

def roberts_x(img):
    kernel = np.array([[ 1, 0],
                       [ 0,-1]], np.float32)
    return np.abs(convolution2d(img, kernel))

def roberts_y(img):
    kernel = np.array([[ 0, 1],
                       [-1, 0]], np.float32)
    return np.abs(convolution2d(img, kernel))

def roberts_combined(img):
    return np.clip((roberts_x(img) + roberts_y(img)) / 2, 0, 255).astype(np.uint8)

def prewitt_x(img):
    kernel = np.array([[-1, 0, 1],
                       [-1, 0, 1],
                       [-1, 0, 1]], np.float32)
    return np.abs(convolution2d(img, kernel))

def prewitt_y(img):
    kernel = np.array([[-1, -1, -1],
                       [ 0,  0,  0],
                       [ 1,  1,  1]], np.float32)
    return np.abs(convolution2d(img, kernel))

def prewitt_combined(img):
    return np.clip((prewitt_x(img) + prewitt_y(img)) / 2, 0, 255).astype(np.uint8)

def canny_edge(img, low=50, high=150):
    gray = rgb_to_gray(img)
    return cv2.Canny(gray, low, high)


# ====================== 5-6. HISTOGRAM EQUALIZATION ======================
def compute_cdf(hist):
    cdf = hist.cumsum().astype(np.float32)
    cdf = cdf / cdf[-1] * 255
    return cdf.astype(np.uint8)

def histogram_equalization(img):
    gray = rgb_to_gray(img)
    hist = compute_histogram(gray)
    cdf = compute_cdf(hist)
    equalized = cdf[gray]
    return equalized

# ====================== 6. NORMALIZATION ======================
def normalize_image(img, new_min=0, new_max=255):
    gray = rgb_to_gray(img)
    min_val, max_val = gray.min(), gray.max()
    if max_val == min_val:
        return gray
    norm = (gray - min_val) * (new_max - new_min) / (max_val - min_val) + new_min
    return norm.astype(np.uint8)

# ====================== 7. THRESHOLDING ======================
def global_threshold(img, thresh=127):
    gray = rgb_to_gray(img)
    return (gray >= thresh).astype(np.uint8) * 255

def adaptive_threshold(img, block_size=15, C=5):
    gray = rgb_to_gray(img)
    h, w = gray.shape
    pad = block_size // 2
    padded = np.pad(gray.astype(np.float32), pad, mode='constant')
    output = np.zeros((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            local_mean = np.mean(padded[i:i+block_size, j:j+block_size])
            output[i, j] = 255 if gray[i, j] > local_mean - C else 0
    return output

# ====================== 8. COLOR RGB ANALYSIS ======================
def split_rgb(img):
    if len(img.shape) == 3:
        return img[:,:,0], img[:,:,1], img[:,:,2]
    return None, None, None

# ====================== 10. HYBRID IMAGES ======================
def hybrid_image(low_img, high_img, cutoff=30):
    """Low freq of A + High freq of B (crops to same size automatically)"""
    # Convert to gray
    low_gray = rgb_to_gray(low_img)
    high_gray = rgb_to_gray(high_img)
    
    # Crop both to the smallest common size (pure NumPy)
    min_h = min(low_gray.shape[0], high_gray.shape[0])
    min_w = min(low_gray.shape[1], high_gray.shape[1])
    
    low_gray = low_gray[:min_h, :min_w]
    high_gray = high_gray[:min_h, :min_w]
    
    # Apply frequency filters
    low = low_pass_freq(low_gray, cutoff)
    high = high_pass_freq(high_gray, cutoff)
    
    # Combine
    return np.clip(low + high, 0, 255).astype(np.uint8)