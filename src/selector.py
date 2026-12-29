from datetime import datetime, timezone
import math


def history_weight(entry, cfg, now=None):
    if not entry:
        return 1.0
    now = now or datetime.now(timezone.utc)
    try:
        stamp = datetime.fromisoformat(entry["last_used"])
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        age = max(0.0, (now - stamp).total_seconds() / 86400)
    except (KeyError, TypeError, ValueError):
        age = 365.0
    recent = math.exp(-math.log(2) * age / cfg["half_life_days"])
    count = max(0, entry.get("times_used", 0))
    return 1 / (1 + cfg["usage_penalty"] * math.sqrt(count) + 2 * recent)


def weighted_order(library, history, cfg, rng, now=None):
    """Sample type, then source, without replacement; ratio independent of pool size."""
    if cfg.reel.get('source_order') == 'ordered':
        return list(library)
    pools = {kind: [m for m in library if m.type == kind] for kind in ("video", "photo")}
    result = []
    while any(pools.values()):
        kinds = [kind for kind, pool in pools.items() if pool]
        weights = [cfg.media_mix[k + "_weight"] for k in kinds]
        if sum(weights) == 0:
            weights = [1] * len(kinds)
        kind = rng.choices(kinds, weights=weights, k=1)[0]
        pool = pools[kind]
        item = rng.choices(pool, weights=[history_weight(history.get(m.id), cfg.history, now)
                                         for m in pool], k=1)[0]
        result.append(item)
        pool.remove(item)
    return result
