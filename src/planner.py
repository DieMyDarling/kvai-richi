from copy import deepcopy
import logging
import math
import random

from .models import ReelItem, ReelPlan, Transition
from .selector import weighted_order

LOG = logging.getLogger(__name__)
PHOTO_MOTIONS = ("static", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "zoom_pan_left", "zoom_pan_right")


def interval_frames(media, cfg):
    fps = cfg.output["fps"]
    if media.type == "photo":
        return 0, round(cfg.photos["shortage_max_duration"] * fps)
    margin = cfg.reel["boundary_margin"] if media.usable_end - media.usable_start > 1 else 0
    return (math.ceil((media.usable_start + margin) * fps),
            math.floor((media.usable_end - margin) * fps))


def choose_transitions(count, style, cfg, rng):
    result = []
    weights = [cfg.transitions[k + "_weight"] for k in ("cut", "dissolve", "fade", "smooth")]
    if style == "clean":
        weights = [0.92, 0.06, 0.02, 0]
    elif style == "dynamic":
        weights = [0.82, 0.10, 0.03, 0.05]
    for _ in range(count - 1):
        kind = rng.choices(["cut", "dissolve", "fade", "smooth"], weights=weights, k=1)[0]
        if kind == "cut":
            result.append(Transition())
            continue
        lo, hi = cfg.transitions["min_duration"], cfg.transitions["max_duration"]
        if kind == "dissolve":
            lo, hi = max(lo, 0.3), min(hi, 0.5)
        elif kind == "smooth":
            kind = rng.choice(["smoothleft", "smoothright"])
            hi = min(hi, 0.35)
        result.append(Transition(kind, max(1, round(rng.uniform(min(lo, hi), hi) * cfg.output["fps"]))))
    return result


def source_slots(ordered, cfg):
    """Offer at most two disjoint windows per long video, retaining source IDs."""
    slots = []
    pending = None
    ordered_mode = cfg.reel.get('source_order') == 'ordered'
    fps = cfg.output['fps']
    gap = round(0.5 * fps)
    minimum = round(max(0.7, cfg.reel['min_clip_duration']) * fps)
    seen = set()
    for media in ordered:
        if media.id in seen:
            continue
        seen.add(media.id)
        lo, hi = interval_frames(media, cfg)
        split = (media.type == 'video' and media.duration >= 15
                 and cfg.reel.get('max_video_segments', 1) == 2
                 and hi - lo >= 2 * minimum + gap)
        middle = (lo + hi - gap) // 2
        slots.append((media, lo, middle if split else hi))
        if pending:
            slots.append(pending)
            pending = None
        if split:
            second = (media, middle + gap, hi)
            if ordered_mode:
                slots.append(second)
            else:
                pending = second
    if pending:
        slots.append(pending)
    return slots


def distribute(frames, capacities, delta, rng):
    """Allocate exact integer frame budget, keeping a little rhythmic variation."""
    while delta > 0:
        available = [i for i, (n, cap) in enumerate(zip(frames, capacities)) if n < cap]
        if not available:
            raise ValueError("Not enough usable frames for this plan")
        rng.shuffle(available)
        step = max(1, delta // len(available))
        for i in available:
            change = min(delta, capacities[i] - frames[i], max(1, round(step * rng.uniform(0.75, 1.25))))
            frames[i] += change
            delta -= change
            if delta == 0:
                break


def validate_plan(plan):
    if plan.fps != 30 or not plan.items or len(plan.transitions) != len(plan.items) - 1:
        raise ValueError("Invalid EDL item/transition count or FPS")
    if any(type(i.frames) is not int or i.frames <= 0 or type(i.start_frame) is not int
           or i.start_frame < 0 or i.type not in {"photo", "video"} for i in plan.items):
        raise ValueError("Invalid EDL item")
    sources = {}
    for item in plan.items:
        sources.setdefault(item.id, []).append(item)
    for items in sources.values():
        if len(items) > 2 or (len(items) > 1 and any(i.type != 'video' for i in items)):
            raise ValueError('A video may appear at most twice; a photo only once')
        if len(items) == 2:
            first, second = sorted(items, key=lambda i: i.start_frame)
            if (first.source, first.fingerprint) != (second.source, second.fingerprint):
                raise ValueError('Repeated source identity mismatch')
            if first.start_frame + first.frames > second.start_frame:
                raise ValueError('Repeated video segments must not overlap')
    if any(i.motion not in PHOTO_MOTIONS for i in plan.items):
        raise ValueError("Unknown photo motion")
    if any(type(i.normalized_offset_frame) is not int or not 0 <= i.normalized_offset_frame <= i.start_frame
           for i in plan.items):
        raise ValueError("Invalid normalized segment offset")
    for index, transition in enumerate(plan.transitions):
        if transition.type not in {"cut", "dissolve", "fade", "smoothleft", "smoothright"}:
            raise ValueError("Unknown transition")
        if type(transition.frames) is not int or transition.frames < 0 or (
            transition.type == "cut") != (transition.frames == 0):
            raise ValueError("Invalid transition duration")
        if transition.frames >= min(plan.items[index].frames, plan.items[index + 1].frames):
            raise ValueError("Transition is longer than adjacent clip")
    for index, item in enumerate(plan.items):
        before = plan.transitions[index - 1].frames if index else 0
        after = plan.transitions[index].frames if index < len(plan.transitions) else 0
        if before + after >= item.frames:
            raise ValueError("Transitions consume an entire clip")
    return plan


def create_plan(library, cfg, history, seed, style="smooth", now=None):
    rng = random.Random(seed)
    fps = cfg.output["fps"]
    target = round(cfg.reel["duration"] * fps)
    ordered = weighted_order(library, history, cfg, rng, now)
    selected, capacities, preferred, bounds = [], [], [], []
    # Prefer 7-10 elements at 20 seconds, adding sources until there is transition headroom.
    for media, lo, hi in source_slots(ordered, cfg):
        cap = hi - lo
        if cap < round(0.7 * fps):
            continue
        if media.type == "photo":
            nominal = rng.uniform(cfg.photos["min_duration"], cfg.photos["max_duration"])
            normal_cap = round(cfg.photos["max_duration"] * fps)
        else:
            low, high = cfg.reel["min_clip_duration"], cfg.reel["max_clip_duration"]
            if style == "clean":
                low = min(high, low * 1.35)
            elif style == "dynamic":
                high = max(low, high * 0.72)
            nominal = rng.uniform(low, high)
            normal_cap = round(cfg.reel["max_clip_duration"] * fps)
            if cap <= normal_cap:
                nominal = cap / fps
        selected.append(media)
        bounds.append((lo, hi))
        capacities.append(cap)
        preferred.append(min(cap, max(1, round(nominal * fps))))
        if (sum(preferred) - round(0.12 * fps) * (len(selected) - 1) >= target
            and sum(min(c, round((cfg.photos["max_duration"] if m.type == "photo"
                     else cfg.reel["max_clip_duration"]) * fps)) for c, m in zip(capacities, selected)) >= target):
            break
    if not selected:
        raise ValueError("No source has at least 0.7 seconds of usable material")
    transitions = choose_transitions(len(selected), style, cfg, rng)
    # A transition occupies frames of both adjacent clips, not extra running time.
    for i, transition in enumerate(transitions):
        transition.frames = min(transition.frames, capacities[i] // 4, capacities[i + 1] // 4)
        if transition.frames == 0:
            transition.type = "cut"
    raw_capacity = sum(capacities)
    overlap = sum(t.frames for t in transitions)
    if raw_capacity - overlap < target <= raw_capacity:
        # Keep enough material by reducing overlaps first, before shortening the Reel.
        needed = target - (raw_capacity - overlap)
        for transition in transitions:
            decrease = min(needed, transition.frames)
            transition.frames -= decrease
            needed -= decrease
            if not transition.frames:
                transition.type = "cut"
    overlap = sum(t.frames for t in transitions)
    actual_target = min(target, raw_capacity - overlap)
    if actual_target < round(cfg.reel["min_duration"] * fps):
        raise ValueError(f"Insufficient material: {actual_target / fps:.1f}s available; "
                         f"need at least {cfg.reel['min_duration']:.1f}s. Add photos/videos.")
    if actual_target < target:
        LOG.warning("Limited material: Reel shortened to %.2fs", actual_target / fps)
    budget = actual_target + overlap
    minima = []
    for i, cap in enumerate(capacities):
        before = transitions[i - 1].frames if i else 0
        after = transitions[i].frames if i < len(transitions) else 0
        nominal_min = (cfg.photos["min_duration"] if selected[i].type == "photo"
                       else cfg.reel["min_clip_duration"])
        minima.append(min(cap, max(round(nominal_min * fps), before + after + 1)))
    if sum(minima) > budget:
        # A short final remainder can require a shorter element than the preferred
        # rhythm. Keep at least 0.7s and never consume it entirely with transitions.
        minima = [min(cap, max(round(0.7 * fps),
            (transitions[i - 1].frames if i else 0) +
            (transitions[i].frames if i < len(transitions) else 0) + 1))
            for i, cap in enumerate(capacities)]
    # Scale the sampled rhythm, then distribute rounding and capacity remainders.
    factor = budget / sum(preferred)
    frames = [min(cap, max(lo, math.floor(p * factor)))
              for p, cap, lo in zip(preferred, capacities, minima)]
    excess = sum(frames) - budget
    while excess > 0:
        options = [i for i in range(len(frames)) if frames[i] > minima[i]]
        if not options:
            raise ValueError("Too many short clips for target duration")
        i = rng.choice(options)
        amount = min(excess, frames[i] - minima[i])
        frames[i] -= amount
        excess -= amount
    distribute(frames, capacities, budget - sum(frames), rng)
    items = []
    for media, length, (lo, hi) in zip(selected, frames, bounds):
        start = rng.randint(lo, hi - length) if media.type == "video" else 0
        motion = rng.choice(PHOTO_MOTIONS) if media.type == "photo" else "static"
        items.append(ReelItem(media.id, media.type, media.source, media.path, media.fingerprint,
                              start, length, motion, source_probe=deepcopy(media.source_probe)))
    plan = ReelPlan(seed, cfg.reel["duration"], fps, items, transitions, style,
                    cfg.to_dict(), deepcopy(history))
    return validate_plan(plan)
