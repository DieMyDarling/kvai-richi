def photo_filter(item, cfg, index=0):
    """Supersampled normalized photos avoid integer-pixel zoom/pan stepping."""
    frames = item.frames
    denominator = max(1, frames - 1)
    progress = f"on/{denominator}"
    maximum = cfg.photos["max_zoom"]
    difference = maximum - 1
    z, x, y = "1", "iw/2-iw/zoom/2", "ih/2-ih/zoom/2"
    if item.motion == "zoom_in":
        z = f"1+{difference}*{progress}"
    elif item.motion == "zoom_out":
        z = f"{maximum}-{difference}*{progress}"
    elif item.motion.startswith('zoom_pan_'):
        z = f'1+{difference}*{progress}'
        direction = f'(1-{progress})' if item.motion.endswith('left') else progress
        x = f'(iw-iw/zoom)*{direction}'
    elif item.motion.startswith("pan_"):
        z = str(maximum)
        if item.motion == "pan_left":
            x = f"(iw-iw/zoom)*(1-{progress})"
        elif item.motion == "pan_right":
            x = f"(iw-iw/zoom)*{progress}"
        elif item.motion == "pan_up":
            y = f"(ih-ih/zoom)*(1-{progress})"
        else:
            y = f"(ih-ih/zoom)*{progress}"
    prefix = ''
    if cfg.normalization.get('framing') == 'auto':
        from PIL import Image
        from ..framing import choose_framing, frame_filter
        with Image.open(item.normalized) as image:
            layout = choose_framing(*image.size, cfg.normalization['crop_tolerance'],
                                    (cfg.normalization['anchor_x'], cfg.normalization['anchor_y']))
        factor = cfg.normalization['photo_supersample']
        # Contained foreground must fit the intersection of all moving crop windows.
        margin = maximum / (2 - maximum) if 'pan_' in item.motion else maximum
        if item.motion == 'static':
            margin = 1
        prefix = frame_filter(layout, 1080 * factor, 1920 * factor, margin, f'photo{index}', rgb=True) + ','
    return (prefix + f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s=1080x1920:fps=30,"
            f"trim=end_frame={frames},setpts=PTS-STARTPTS,setsar=1,"
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,"
            f"fps=30:eof_action=pass,tpad=stop_mode=clone:stop=1,trim=end_frame={frames},settb=1/30")
