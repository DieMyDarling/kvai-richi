def join_graph(plan, *, cfr=False):
    filters = []
    previous = "v0"
    elapsed = plan.items[0].frames
    for index, transition in enumerate(plan.transitions):
        current = f"v{index + 1}"
        joined = f"join{index}"
        if transition.type == "cut":
            rate = ',fps=30:eof_action=pass' if cfr else ''
            filters.append(f"[{previous}][{current}]concat=n=2:v=1:a=0{rate},settb=1/30[{joined}]")
        else:
            offset = (elapsed - transition.frames) / plan.fps
            duration = transition.frames / plan.fps
            # FFmpeg's dissolve is a random-pixel wipe, not a smooth crossfade.
            effect = "fade" if transition.type == "dissolve" else transition.type
            filters.append(f"[{previous}][{current}]xfade=transition={effect}:"
                           f"duration={duration:.9f}:offset={offset:.9f},settb=1/30[{joined}]")
        elapsed += plan.items[index + 1].frames - transition.frames
        previous = joined
    # Every input is already CFR. A second fps filter after concat can discard the
    # final frame because concat/xfade's EOF timestamp equals its presentation time.
    # FFmpeg 7 can round xfade EOF down by up to two frames. Bound the tail
    # extension; larger frame-budget errors still fail the output contract.
    filters.append(f"[{previous}]tpad=stop_mode=clone:stop=2,trim=end_frame={plan.frames},setpts=N/(30*TB),"
                   "format=yuv420p,setsar=1,"
                   "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited[outv]")
    return filters
