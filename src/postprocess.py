import numpy as np
import cv2

def adaptive_refinement(prob_map):
    if hasattr(prob_map, 'cpu'):
        prob_map = prob_map.cpu().numpy()
    gx = cv2.Sobel(prob_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prob_map, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    grad_norm = grad_mag / (grad_mag.max() + 1e-6)
    enhanced = 0.6 * prob_map + 0.4 * grad_norm
    enhanced = cv2.GaussianBlur(enhanced, (3,3), 0)
    mu = np.mean(enhanced)
    sigma = np.std(enhanced)
    threshold = mu + 0.3 * sigma
    mask = (enhanced > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    return mask, threshold, mu

def rle_encode(mask):
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)
