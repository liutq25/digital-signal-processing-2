"""Evaluate a fixed output region while retaining real image context at native resolution."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def surrounding_crop(image, box, side=512):
    """Return a square around a 256px output box, reflecting only at the original photo border."""
    x0, y0, x1, y1 = box
    if x1-x0 != 256 or y1-y0 != 256 or side < 256 or (side-256) % 64:
        raise ValueError("Expected a 256px box and a context margin aligned to 32px")
    height, width = image.shape[:2]
    if min(x0, y0) < 0 or x1 > width or y1 > height:
        raise ValueError("The score box must fit inside the input image")
    margin = (side-256)//2
    left, top, right, bottom = x0-margin, y0-margin, x1+margin, y1+margin
    tile = image[max(0, top):min(height, bottom), max(0, left):min(width, right)]
    pad = [max(0, -left), max(0, right-width), max(0, -top), max(0, bottom-height)]
    if any(pad):
        tile = cv2.copyMakeBorder(tile, pad[2], pad[3], pad[0], pad[1], cv2.BORDER_REFLECT_101)
    if tile.shape[:2] != (side, side):
        raise ValueError("Context extraction produced an incorrect shape")
    return tile, pad


@torch.inference_mode()
def predict_esdnet(model, image):
    """Symmetric reflection to a multiple of 32, followed by exact output unpadding."""
    height, width = image.shape[:2]
    total_h, total_w = (-height) % 32, (-width) % 32
    top, left = total_h//2, total_w//2
    pad = (left, total_w-left, top, total_h-top)
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
    tensor = tensor.to(next(model.parameters()).device)
    if any(pad):
        tensor = F.pad(tensor, pad, mode="reflect")
    output = model(tensor)[0][0, :, top:top+height, left:left+width]
    return output.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def feature_array(image, sigma):
    """Use the same explicit noise level in every pixel of a CNN context."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("The noise level must be finite and nonnegative")
    return np.dstack((image, np.full(image.shape[:2], sigma, dtype=np.float32)))
