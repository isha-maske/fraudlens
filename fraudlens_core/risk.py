"""Risk engine: combines the three detectors into one score and a level."""
from . import config


def combine(ml: float, anomaly: float, graph: float,
            w_ml: float = None, w_an: float = None, w_g: float = None) -> float:
    w_ml = config.W_ML if w_ml is None else w_ml
    w_an = config.W_ANOMALY if w_an is None else w_an
    w_g = config.W_GRAPH if w_g is None else w_g
    clip = lambda x: min(1.0, max(0.0, float(x or 0.0)))
    return w_ml * clip(ml) + w_an * clip(anomaly) + w_g * clip(graph)


def level(score: float) -> str:
    if score >= config.HIGH_RISK:
        return "high"
    if score >= config.MEDIUM_RISK:
        return "medium"
    return "low"


def ml_risk_from_genuine_prob(p_genuine: float, p_ref: float) -> float:
    """Turn the click model's P(genuine) into a fraud risk in [0, 1].

    p_ref = median P(genuine) of truly genuine clicks on validation data.
    A click that looks as genuine as a typical genuine click -> risk 0;
    a click with P(genuine) ~ 0 -> risk 1.
    """
    if p_ref <= 0:
        return 0.0
    return max(0.0, 1.0 - min(1.0, p_genuine / p_ref))


def normalise_anomaly(raw: float, lo: float, hi: float) -> float:
    """Map Isolation Forest -score_samples to [0, 1] using training percentiles."""
    if hi <= lo:
        return 0.0
    return min(1.0, max(0.0, (raw - lo) / (hi - lo)))
