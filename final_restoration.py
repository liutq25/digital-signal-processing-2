"""Course final pipeline: conditional joint DSP and a selectable CNN backend."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
from restoration import Restorer, estimate_sigma
from tiny_cnn import CourseRestorer
from joint_spectral import estimate_interference_joint


def denoise_tiled(backend, image, sigma, tile_size=256, halo=192):
    """Crop only tile cores; globally aligned context avoids visible seams.

    DRUNet uses 192-pixel context (architecture's receptive-field radius <192);
    CourseCNN needs only16. Noise level is estimated once for the whole image.
    Large inputs are bounded to (tile_size+2*halo)^2 per CNN call. DSP remains
    global. Tiling is a memory option, not an acceleration guarantee.
    """
    image = np.asarray(image, dtype='float32')
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1 or not np.isfinite(image).all():
        raise ValueError('Expected nonempty finite HWC RGB image')
    if not isinstance(tile_size, int) or tile_size < 8 or tile_size%8:
        raise ValueError('tile_size must be a positive multiple of8')
    if not isinstance(halo, int) or halo < 0 or halo%8:
        raise ValueError('halo must be a nonnegative multiple of8')
    if not np.isfinite(sigma) or not 0 <= sigma <= 1:
        raise ValueError('sigma must be in [0,1]')
    h, w = image.shape[:2]; output = np.empty_like(image)
    for sy in range(0, h, tile_size):
        for sx in range(0, w, tile_size):
            ey, ex = min(h, sy+tile_size), min(w, sx+tile_size)
            y0, x0 = max(0, sy-halo), max(0, sx-halo)
            y1, x1 = min(h, ey+halo), min(w, ex+halo)
            # sy/sx and halo align to8. Align the context's far side as well.
            y1, x1 = min(h, (y1+7)//8*8), min(w, (x1+7)//8*8)
            restored = backend.denoise(image[y0:y1, x0:x1], sigma)
            output[sy:ey, sx:ex] = restored[sy-y0:ey-y0, sx-x0:ex-x0]
    return output


class FinalRestorer:
    def __init__(self, cnn='drunet', tile_size=0, threads=4):
        if cnn not in ('drunet', 'course'):
            raise ValueError('cnn must be drunet or course')
        if not isinstance(tile_size, int) or tile_size < 0 or (tile_size and tile_size%8):
            raise ValueError('tile_size must be0 or a positive multiple of8')
        self.cnn, self.tile_size = cnn, tile_size
        self.backend = Restorer(device='cpu', threads=threads) if cnn == 'drunet' else CourseRestorer(threads=threads)

    def denoise(self, image, sigma=None):
        level = estimate_sigma(image) if sigma is None else float(sigma)
        if self.tile_size:
            return denoise_tiled(self.backend, image, level, self.tile_size, 192 if self.cnn == 'drunet' else 16)
        return self.backend.denoise(image, level)

    def restore(self, image, sigma=None, periodic=True, strength=1.):
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError('strength must be in [0,1]')
        filtered, peaks = estimate_interference_joint(image) if periodic and strength else (np.asarray(image, dtype='float32'), [])
        filtered = np.asarray(image, dtype='float32')+strength*(filtered-np.asarray(image, dtype='float32'))
        level = estimate_sigma(filtered) if sigma is None else float(sigma)
        result = self.denoise(filtered, level)
        return result, dict(method='conditional_joint' if periodic and strength else 'cnn_only', cnn=self.cnn,
                            sigma=level, strength=float(strength), peaks=peaks, tile_size=self.tile_size,
                            cnn_provenance='public pretrained DRUNet' if self.cnn == 'drunet' else 'locally trained course CNN')
