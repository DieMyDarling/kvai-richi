"""Geometry-only framing. A future tracker can supply the normalized anchor."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Framing:
    mode: str
    anchor_x: float = 0.5
    anchor_y: float = 0.5


def choose_framing(width, height, tolerance=0.06, anchor=(0.5, 0.5)):
    if width <= 0 or height <= 0 or any(not 0 <= n <= 1 for n in anchor):
        raise ValueError('Invalid framing geometry')
    close = abs(width / height / (9 / 16) - 1) <= tolerance
    return Framing('cover' if close else 'contain_blur', *anchor)


def frame_filter(layout, width=1080, height=1920, margin=1.0, label='frame', rgb=False):
    x, y = layout.anchor_x, layout.anchor_y
    if layout.mode == 'cover':
        return (f'scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,'
                f'crop={width}:{height}:(iw-ow)*{x}:(ih-oh)*{y},setsar=1')
    fw, fh = int(width / margin) // 2 * 2, int(height / margin) // 2 * 2
    composition = f'overlay=(W-w)*{x}:(H-h)*{y}' + (':format=rgb,format=rgb24' if rgb else '')
    return (f'split[{label}bg][{label}fg];'
            f'[{label}bg]scale=270:480:force_original_aspect_ratio=increase:force_divisible_by=2,'
            f'crop=270:480,gblur=sigma=12,scale={width}:{height},setsar=1[{label}base];'
            f'[{label}fg]scale={fw}:{fh}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1[{label}top];'
            f'[{label}base][{label}top]{composition},setsar=1')
