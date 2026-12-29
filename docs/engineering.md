# How the editor works

1. Probe and normalize local sources. Respect rotation metadata and EXIF.
   Convert HDR inputs to SDR where needed. Keep original files untouched.
2. Inspect video for usable intervals. Motion, sharpness, exposure and scene
   boundaries help avoid unstable edges.
3. Create a frame-budgeted edit plan. A seed controls selection, while cached
   usage history helps diversify later runs. Photos can use Ken Burns movement.
4. Assemble transitions with FFmpeg and write the MP4, JSON EDL and FFmpeg graph.

The plan stores paths to the normalized assets. Keep the cache at the same
location for replay. A seeded run is deterministic with the corresponding
inputs, configuration and history state. Exact encoding bytes may change with
FFmpeg builds.

The demo decodes the complete MP4 and checks its H.264 codec, pixel format,
resolution, duration, frame rate, frame count and absence of audio. Read
[the receipt](verified.json) for the measured run. The wall time includes
normalization, analysis and rendering. It excludes fixture generation and the
verification pass and is a single observation on one machine.
