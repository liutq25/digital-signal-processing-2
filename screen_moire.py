"""Local Fourier suppression of colored moiré on a photographed screen interface."""
import cv2
import numpy as np
from scipy import fft, ndimage


# Corrections propagate from coarse to fine. Thresholds refer to 8-bit input levels.
SIDE = 64
HOP = SIDE // 2
TAPER = np.hanning(SIDE + 1)[:-1].astype(np.float32)
WINDOW = np.outer(TAPER, TAPER)
WINDOW_SQUARED = WINDOW**2
NORMALIZATION = TAPER[:HOP]**2 + TAPER[HOP:]**2
SUB_TAPER = np.hanning(HOP+1)[:-1].astype(np.float32)
SUB_WINDOW = np.tile(np.outer(SUB_TAPER, SUB_TAPER), (2, 2))
BASIS = np.exp(-2j*np.pi*np.outer(np.arange(SIDE), np.arange(SIDE))/SIDE).astype(np.complex64)
FREQUENCY = np.rint(fft.fftfreq(SIDE)*SIDE).astype(int)
KY, KX = np.meshgrid(FREQUENCY, FREQUENCY, indexing="ij")
RADIUS = np.hypot(KY, KX)
SEARCH = (RADIUS >= 3.) & (RADIUS <= .60*SIDE)
HALF = SEARCH & ((KX > 0) | ((KX == 0) & (KY > 0)))
OPPONENT = np.array([[.2126, .7152, .0722], [1, -1, 0], [0, -1, 1]], np.float32)
TO_RGB = np.linalg.inv(OPPONENT).astype(np.float32)


def local_peaks(power, minimum_rms, limit):
    """Require an isolated maximum with both absolute amplitude and spectral concentration."""
    threshold = max((minimum_rms*WINDOW.sum())**2 / 2, .010*power[SEARCH].sum())
    maxima = HALF & (power >= threshold) & (power == ndimage.maximum_filter(power, 5, mode="wrap"))
    coords = np.argwhere(maxima)
    if not len(coords):
        return []
    order = np.argsort(power[maxima])[::-1]
    return [tuple(coords[k]) for k in order[:limit]]


def pass_peaks(peaks):
    """Symmetric, tapered frequency neighborhoods include moderate within-window drift."""
    mask = np.zeros((SIDE, SIDE), np.float32)
    for i, j in peaks:
        inner = 1.1 + .055*RADIUS[i, j]
        reach = int(np.ceil(inner + 1.8))
        indices = np.arange(-reach, reach+1)
        distance = np.hypot(indices[:, None], indices[None, :])
        patch = np.clip((inner+1.8-distance)/1.8, 0, 1).astype(np.float32)
        for sign in (1, -1):
            box = np.ix_((sign*i+indices) % SIDE, (sign*j+indices) % SIDE)
            mask[box] = np.maximum(mask[box], patch)
    return mask


def repeated_color(sample, spectrum, peaks):
    # Demodulate each quarter separately, including its offset in the parent window.
    # An isolated chromatic edge can have a strong FFT peak confined to a few quarters.
    color = sample[:, :, 1:]
    for i, j in peaks:
        v = spectrum[i, j, 1:] / WINDOW.sum()
        power = np.vdot(v, v).real
        wave = (BASIS[i, :, None]*BASIS[j, None, :])*SUB_WINDOW
        quarters = (color*wave[:, :, None]).reshape(2, HOP, 2, HOP, 2).sum(axis=(1, 3))
        aligned = (quarters @ v.conj()).real / (SUB_TAPER.sum()**2 * power)
        if np.count_nonzero(aligned > .30) >= 3:
            return True
    return False


def structure_weight(highpass):
    # Sharp text and color boundaries must not contribute large sidelobes in the FFT.
    luma = np.abs(highpass[:, :, 0])
    chroma = np.maximum(np.abs(highpass[:, :, 1]), np.abs(highpass[:, :, 2]))
    return np.clip(np.minimum((45-luma)/20, (64-chroma)/27), 0, 1)


def long_rules(planes):
    """Find thin UI bars whose signed contrast persists along a long straight span."""
    height, width = planes.shape[:2]
    reduced = cv2.resize(planes, (max(1, width//8), height), interpolation=cv2.INTER_AREA)
    mean = cv2.blur(reduced, (15, 3))
    padded = np.pad(mean, ((24, 24), (0, 0), (0, 0)), mode="edge")
    contrast = np.zeros(mean.shape[:2], np.float32)
    for offset in (9, 24):
        left = mean-padded[24-offset:24-offset+height]
        right = mean-padded[24+offset:24+offset+height]
        signed = np.maximum(np.minimum(left, right), np.minimum(-left, -right))
        contrast = np.maximum(contrast, signed.max(axis=2))
    jump = np.abs(padded[26:26+height]-padded[22:22+height])
    steep = np.maximum(jump[:, :, 0], .55*jump[:, :, 1:].max(axis=2))
    near_border = cv2.dilate(steep, np.ones((35, 1), np.uint8))
    contrast *= np.clip((near_border-3.0)/3.0, 0, 1)
    sustained = cv2.erode(contrast, np.ones((1, 15), np.uint8))
    return cv2.resize(np.clip((sustained-6)/4, 0, 1), (width, height), interpolation=cv2.INTER_LINEAR)


def protect_interface(native):
    # At full resolution a single dark stroke or colored icon can occupy just a few pixels.
    y = np.ascontiguousarray(native[:, :, 0])
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=.125)
    edges = (cv2.magnitude(dx, dy) > 16) | (np.abs(y-cv2.GaussianBlur(y, (0, 0), 2.)) > 22)
    smooth_color = cv2.GaussianBlur(native[:, :, 1:], (0, 0), 4.)
    rg, bg = smooth_color[:, :, 0], smooth_color[:, :, 1]
    spread = np.maximum(np.maximum(np.abs(rg), np.abs(bg)), np.abs(rg-bg))
    # Preserve saturated single-pixel marks even when their surrounding background is neutral.
    core = np.maximum(np.abs(native[:, :, 1]), np.abs(native[:, :, 2])) > 85
    distance = cv2.distanceTransform((~(edges | core)).astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.clip((distance-.95)/3, 0, 1)*np.clip((59-spread)/24, 0, 1)
    weight *= 1-long_rules(native)
    weight *= 1-long_rules(native.transpose(1, 0, 2)).T
    return weight


def octave_correction(level, inherited):
    h, w = level.shape[:2]
    pad = ((HOP, HOP+(-h) % HOP), (HOP, HOP+(-w) % HOP), (0, 0))
    high = level - cv2.GaussianBlur(level, (0, 0), 3.5)
    safe = structure_weight(high)
    high *= safe[:, :, None]
    analysis = np.pad(high, pad, mode="reflect")
    del high
    # Remove only what remains of each measured peak after the coarser prediction.
    # A broad fringe can carry much more energy than a single Laplacian octave.
    residual = level-inherited
    mass = cv2.GaussianBlur(safe, (0, 0), 6.5)
    local_mean = cv2.GaussianBlur(residual*safe[:, :, None], (0, 0), 6.5)
    detail = residual - local_mean/np.maximum(mass, 1.e-4)[:, :, None]
    del residual
    detail *= safe[:, :, None]
    synthesis = np.pad(detail, pad, mode="reflect")
    del detail
    field = np.zeros_like(analysis)
    support = np.zeros(field.shape[:2], np.float32)
    candidates = {}
    rows = (analysis.shape[0]-SIDE)//HOP+1
    cols = (analysis.shape[1]-SIDE)//HOP+1
    detected = np.zeros((rows, cols), np.uint8)
    for y in range(0, analysis.shape[0]-SIDE+1, HOP):
        for x in range(0, analysis.shape[1]-SIDE+1, HOP):
            box = (slice(y, y+SIDE), slice(x, x+SIDE))
            sample = analysis[box]
            quadrants = sample[:, :, 1:].reshape(2, HOP, 2, HOP, 2)
            colorful = np.mean(quadrants**2, axis=4) > 1.6**2
            if np.count_nonzero(colorful.mean(axis=(1, 3)) > .45) < 3:
                continue
            transformed = fft.fft2(sample*WINDOW[:, :, None], axes=(0, 1))
            power = np.abs(transformed)**2
            color_peaks = local_peaks((power[:, :, 1]+power[:, :, 2])*.5, .95, 7)
            if not color_peaks or not repeated_color(sample, transformed, color_peaks):
                continue
            candidates[y, x] = (color_peaks, local_peaks(power[:, :, 0], 1.25, 4))
            detected[y//HOP, x//HOP] = 1
    neighbors = cv2.boxFilter(detected, cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    surviving = ((detected != 0) & (neighbors >= 4)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(surviving, connectivity=8)
    clusters = stats[:, cv2.CC_STAT_AREA] >= 7
    clusters[0] = False
    # In a nearly uniform panel, strong narrow peaks can coexist with diffuse sidebands.
    # Extend the attenuation to that octave's residual only inside such panels.
    cells = np.pad(level, pad, mode="reflect").reshape(rows+1, HOP, cols+1, HOP, 3).mean(axis=(1, 3))
    hits = 0
    for (y, x), (color_peaks, luma_peaks) in candidates.items():
        row, col = y//HOP, x//HOP
        if not clusters[labels[row, col]]:
            continue
        hits += 1
        box = (slice(y, y+SIDE), slice(x, x+SIDE))
        spread = np.ptp(cells[row:row+2, col:col+2].reshape(4, 3), axis=0).max()
        flat = .76*np.clip((14-spread)/9, 0, 1)
        chroma = pass_peaks(color_peaks)
        luma = np.maximum(chroma, pass_peaks(luma_peaks)) if luma_peaks else chroma
        coeff = fft.fft2(synthesis[box]*WINDOW[:, :, None], axes=(0, 1))
        coeff[:, :, 0] *= luma + .6*flat*(1-luma)
        coeff[:, :, 1:] *= (chroma + flat*(1-chroma))[:, :, None]
        field[box] += fft.ifft2(coeff, axes=(0, 1)).real*WINDOW[:, :, None]
        support[box] += WINDOW_SQUARED
    crop = (slice(HOP, HOP+h), slice(HOP, HOP+w))
    norm = NORMALIZATION[np.arange(h) % HOP, None] * NORMALIZATION[None, np.arange(w) % HOP]
    field = field[crop] / norm[:, :, None]
    support = support[crop] / norm
    return field, support, dict(windows=rows*cols, accepted_windows=hits)


def suppress_ui_moire(image):
    """Return filtered RGB, the CNN's support and a record, in native image coordinates."""
    if min(image.shape[:2]) < SIDE:
        return image, None, dict(accepted=False, reason="image smaller than a Fourier window", octaves=[])
    levels = [cv2.transform(image, OPPONENT * 255)]
    while min(levels[-1].shape[:2]) >= SIDE and len(levels) <= 6:
        levels.append(cv2.pyrDown(levels[-1]))
    field = np.zeros_like(levels[-1])
    support = np.zeros(field.shape[:2], np.float32)
    records = []
    for k in reversed(range(len(levels)-1)):
        current = levels[k]
        h, w = current.shape[:2]
        field = cv2.pyrUp(field, dstsize=(w, h))
        added, evidence, record = octave_correction(current, field)
        field += added
        support = np.maximum(cv2.pyrUp(support, dstsize=(w, h)), evidence)
        records.append(dict(scale=2**k, **record))
    accepted = any(r["accepted_windows"] for r in records)
    info = dict(accepted=accepted, octaves=records[::-1], window_pixels=SIDE, hop_pixels=HOP,
                reason="local chromatic peaks" if accepted else "no local chromatic peaks")
    if not accepted:
        return image, None, info
    native = levels[0]
    # Do not attenuate the cores of saturated icons or let a coarse octave bleed across a fine stroke.
    protection = protect_interface(native)
    correction = cv2.transform(field, TO_RGB)
    np.clip(correction, -44., 44., out=correction)
    correction *= protection[:, :, None] / 255
    filtered = np.clip(image-correction, 0, 1)
    support = np.clip(support, 0, 1)*protection
    info.update(cnn_support_mean=float(support.mean()))
    return filtered, support, info
