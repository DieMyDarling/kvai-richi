# Kvai Richi

[![Offline edit](https://github.com/DieMyDarling/kvai-richi/actions/workflows/offline.yml/badge.svg)](https://github.com/DieMyDarling/kvai-richi/actions/workflows/offline.yml)

**A local editor that finds usable footage and builds a vertical cut you can replay.** Give it a folder of photos and video. It analyzes the source clips, chooses frame ranges and exports a vertical MP4 with its edit decision list and FFmpeg graph.

[Watch the 12-second demo](docs/demo.mp4) · [Verification receipt](docs/verified.json) · [Engineering notes](docs/engineering.md) · [По-русски](docs/README.ru.md)

![Animated preview of the synthetic edit](docs/preview.gif)

## What the edit does

Mixed phone footage comes with different resolutions, rotation metadata and uneven openings. Kvai Richi prepares a common vertical frame, looks for stable intervals within the videos and builds a timed sequence around the clips and stills. A seed and saved usage history let the editor make variants. The exported plan records the ranges, photo motion and transitions that reached the final render.

```mermaid
flowchart LR
    A[Photos and videos] --> B[Probe and normalize]
    B --> C[Analyze usable intervals]
    C --> D[Plan cuts using a seed]
    D --> E[Render in FFmpeg]
    E --> F[MP4]
    D --> G[JSON EDL]
    E --> H[FFmpeg graph]
```

| Verified demo | Result |
| --- | --- |
| Video | 1080 × 1920, H.264, yuv420p |
| Timeline | 12 seconds, 360 frames at 30 fps |
| Audio | Silent |
| Verification | Full video decode and saved plan checked |

## Run it

Use Python 3.11+ and FFmpeg 7+ with `ffprobe`, `zscale`, `tonemap` and `libx264` on your path. The demo uses `libx265` to generate one of its synthetic input clips.

```sh
python -m pip install -r requirements.txt
python scripts/demo.py
```

Each demo run creates a folder in `work/` with the synthetic inputs, output video, edit plan, cache and verification receipt. With Docker Compose, run:

```sh
docker compose run --rm --build editor
```

The build downloads runtime dependencies. The editor container runs without network access.

### Work with your footage

```sh
python make_reel.py --input media --output output --cache cache --duration 20 --seed 42
python make_reel.py --plan output/reel_YYYYMMDD_001.json --output output --cache cache
```

Keep the normalized files where the plan references them. Use `--help` for the full CLI. To run the tests:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

This public package covers local, silent editing. The hosted Telegram integration and its operational configuration are maintained separately. [Release history](CHANGELOG.md) · [Asset and reuse notes](NOTICE.md)
