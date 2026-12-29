from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import logging
import os
import tempfile

LOG = logging.getLogger(__name__)
NORMALIZATION_VERSION = 2
ANALYSIS_VERSION = 2


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_identity(path: Path):
    # Stable path identity; distinct files with the same stem never collide.
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:24]


def fingerprint(path: Path):
    stat = path.stat()
    return signature([str(path.resolve()), stat.st_size, stat.st_mtime_ns])


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {} if default is None else default
    except (ValueError, UnicodeError):
        LOG.warning("Invalid JSON in %s; rebuilding this cache", path)
        return {} if default is None else default


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def normalization_key(cfg):
    return signature([NORMALIZATION_VERSION, cfg.output["width"], cfg.output["height"],
                      cfg.output["fps"], cfg.normalization])


def analysis_key(cfg):
    return signature([ANALYSIS_VERSION, normalization_key(cfg), cfg.analysis])


def cache_valid(entry, source_fingerprint, norm_key, anal_key=None):
    ok = bool(entry and entry.get("fingerprint") == source_fingerprint
              and entry.get("normalization_key") == norm_key
              and Path(entry.get("media", {}).get("path", "__missing__")).is_file())
    return ok and (anal_key is None or entry.get("analysis_key") == anal_key)


def record_usage(history, items, now=None):
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    seen = set()
    for item in items:
        if item.id in seen:
            continue
        seen.add(item.id)
        previous = history.get(item.id, {})
        history[item.id] = dict(source=item.source,
            times_used=previous.get("times_used", 0) + 1, last_used=stamp)


@contextmanager
def cache_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError(f"Cache is locked: {lock}. Another run may be active. "
                         "After a crash, check that it stopped before removing this file.") from None
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)
