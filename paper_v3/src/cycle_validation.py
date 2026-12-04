"""Check that a proposed chromatic sinusoid predicts RGB variation on other periods."""
import numpy as np

from pnp_varpro import _phases_from_peaks
from paper_v3.src.component_varpro import estimate_components
from paper_v3.src.contextual_varpro import candidate_fields


MIN_CYCLE_SCORE = 0.5


def cross_cycle_score(chroma, phase):
    """Fraction of fitted energy explained when extrapolating between odd and even cycles."""
    h, w = phase.shape
    cycles = phase / (2*np.pi)
    folds = np.floor(cycles).astype(np.int64) % 2
    grid = int(np.clip(np.ptp(cycles) // 5, 1, 3))
    yy, xx = np.mgrid[:h, :w]
    trend = np.stack((np.ones_like(cycles), yy/h, xx/w), axis=-1)
    pair = np.stack((np.cos(phase), np.sin(phase)), axis=-1)
    data = np.concatenate((pair, chroma), axis=-1)
    total, transfer = 0.0, 0.0
    for row in np.array_split(np.arange(h), grid):
        for col in np.array_split(np.arange(w), grid):
            block = np.s_[row[0]:row[-1]+1, col[0]:col[-1]+1]
            fits = []
            for parity in (0, 1):
                mask = folds[block] == parity
                if np.count_nonzero(mask) < 12:
                    break
                plane, samples = trend[block][mask], data[block][mask]
                # Fit the nuisance color plane separately in each fold.
                rem = samples - plane @ np.linalg.lstsq(plane, samples, rcond=None)[0]
                basis, color = rem[:, :2], rem[:, 2:]
                coeff, _, rank, _ = np.linalg.lstsq(basis, color, rcond=None)
                if rank < 2:
                    break
                fits.append((basis, color, coeff))
            if len(fits) == 2:
                for (basis, color, own), (_, _, other) in (fits, fits[::-1]):
                    predicted = basis @ other
                    total += float(np.sum((basis @ own)**2))
                    transfer += float(np.sum(predicted*(2*color - predicted)))
    return transfer / total if total > 1e-10 else 0.0


def estimate_validated_components(image, *, device="cuda", compare=False):
    image = np.asarray(image, dtype=np.float32)
    output, kept, info = estimate_components(image, device=device, compare=compare)
    if compare:
        info["exp7_output"] = output
    if info["branch"] != "context" or not kept:
        return output, kept, info
    chroma = image - image.mean(axis=2, keepdims=True)
    phases = _phases_from_peaks(image.shape, kept)
    scores = [cross_cycle_score(chroma[::2, ::2], phase[::2, ::2]) for phase in phases]
    use = [value >= MIN_CYCLE_SCORE for value in scores]
    info.update(cross_cycle_scores=scores, cross_cycle_applied=use)
    if all(use):
        return output, kept, info
    if not any(use):
        return image.copy(), [], info
    # Recreate the joint amplitude fit only for a partially rejected context bank.
    fields, _, candidates = candidate_fields(image, device=device)
    flags = info["context"]["applied"]
    prior_fields = [field for field, flag in zip(fields, flags, strict=True) if flag]
    repeated = [peak for peak, flag in zip(candidates, flags, strict=True) if flag]
    if repeated != kept:
        raise RuntimeError("Candidate identities changed when recovering their amplitude fields")
    kept_fields = [field for field, flag in zip(prior_fields, use, strict=True) if flag]
    output = np.clip(image - np.sum(kept_fields, axis=0), 0, 1)
    return output, [peak for peak, flag in zip(kept, use, strict=True) if flag], info
