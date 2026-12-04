"""Choose whether to apply a tone-preserving CNN correction from the observed chromatic detail."""
import cv2
import numpy as np

from restore_photo import preserve_tone


def chroma_detail_8bit(rgb):
    """Measure fine chromatic variation in the half of the crop with weaker luminance edges."""
    image = np.asarray(rgb, np.float32)
    luminance = image @ np.array([0.299, 0.587, 0.114], np.float32)
    smooth = cv2.GaussianBlur(luminance, (0, 0), 2.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    edge = cv2.GaussianBlur(gx*gx + gy*gy, (0, 0), 3)
    chroma = image - image.mean(axis=2, keepdims=True)
    fine = chroma - cv2.GaussianBlur(chroma, (0, 0), 1.4)
    power = cv2.GaussianBlur((fine*fine).mean(axis=2), (0, 0), 3)
    region = power[edge <= np.median(edge)]
    return float(255*np.sqrt(np.maximum(0, np.minimum(region, np.quantile(region, 0.90)).mean())))


def use_cnn(detail, cutoff):
    return cutoff is not None and detail >= cutoff


def restore_crop(observed, filtered, cnn_predict, cutoff):
    detail = chroma_detail_8bit(observed)
    apply = use_cnn(detail, cutoff)
    restored = preserve_tone(filtered, cnn_predict(filtered)) if apply else filtered
    return restored, dict(chroma_detail_8bit=detail, applied_cnn=apply)
