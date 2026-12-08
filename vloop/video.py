"""Video frames as VLoop saw them in training and evaluation.

Frames are sampled at the centers of ``num_frames`` equal bins over the clip (or over ``[start, end]``), each taken
as the first decoded frame at or after its target time, and resized so that height and width are multiples of 28
with at most ``max_pixels`` pixels (Qwen2.5-VL). The returned ``fps`` is the sampling rate over the clip, which the
processor turns into the time interval between frames for the multimodal positions.
"""
from __future__ import annotations

import math

import numpy as np


def resize_shape(height, width, max_pixels, factor=28):
    """Largest (h, w), multiples of ``factor`` and no larger than the source, with h * w <= max_pixels."""
    scale = min(1.0, math.sqrt(max_pixels / (height * width)))
    h = max(factor, math.floor(height * scale / factor) * factor)
    w = max(factor, math.floor(width * scale / factor) * factor)
    while h * w > max_pixels:
        if h >= w:
            h -= factor
        else:
            w -= factor
    return h, w


def sample_frames(path, num_frames=16, max_pixels=200704, start=None, end=None, *, factor=28, resize=True):
    """Return ``(frames [T, H, W, 3] uint8, fps, decoded_times)``.

    Short clips get fewer frames: at most one frame per two source frames, rounded to an even count (the vision
    encoder groups two frames per temporal patch). ``resize=False`` keeps the source resolution (Qwen3-VL resizes
    afterwards with its own rule).
    """
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        duration = (float(stream.duration * stream.time_base) if stream.duration
                    else float(container.duration or 0) / av.time_base)
        lo = max(0.0, float(start or 0))
        hi = min(duration, float(end)) if end is not None else duration
        if duration <= 0 or hi <= lo:
            raise ValueError(f"invalid video interval for {path}")
        n = max(2, min(num_frames, int(math.ceil((hi - lo) * float(stream.average_rate or 1.0) / 2)) * 2))
        if resize:
            height, width = resize_shape(stream.height, stream.width, max_pixels, factor)
        targets = lo + (np.arange(n) + 0.5) * (hi - lo) / n
        origin = float((stream.start_time or 0) * stream.time_base)
        frames, times = [], []
        for target in targets:
            container.seek(int((target + origin) / stream.time_base), backward=True, any_frame=False, stream=stream)
            selected = None
            for frame in container.decode(stream):
                selected = frame
                if frame.time is not None and frame.time >= target + origin:
                    break
            if selected is None or selected.time is None:
                raise ValueError(f"could not decode a frame near {target:.3f}s in {path}")
            times.append(float(selected.time) - origin)
            frames.append(selected.reformat(width=width, height=height, format="rgb24").to_ndarray() if resize
                          else selected.to_ndarray(format="rgb24"))
    return np.stack(frames), n / (hi - lo), times


# ----- Qwen3-VL ----------------------------------------------------------------------------------------------------
# Same frame selection, decoded at native resolution, then Qwen3-VL's official per-frame resize (qwen-vl-utils 0.0.14
# smart_resize to multiples of 32, torchvision bicubic with antialiasing), with the settings of Qwen's Video-MME
# evaluation: min 3,584 and max 401,408 pixels per frame. Time enters the prompt as one "<t seconds>" text timestamp
# per temporal patch (two frames).
QWEN3_FACTOR = 32
QWEN3_TEMPORAL_PATCH = 2
QWEN3_FRAME_CEILING = 768 * QWEN3_FACTOR * QWEN3_FACTOR
QWEN3_TOTAL_PIXELS = 19267584
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"


def qwen3_frame_shape(height, width, nframes, min_pixels=3584, max_pixels=401408, total_pixels=QWEN3_TOTAL_PIXELS):
    from qwen_vl_utils.vision_process import smart_resize

    cap = max(min(QWEN3_FRAME_CEILING, total_pixels / nframes * QWEN3_TEMPORAL_PATCH), int(min_pixels * 1.05))
    return smart_resize(height, width, factor=QWEN3_FACTOR, min_pixels=min_pixels, max_pixels=min(max_pixels, cap))


def qwen3_resize(frames, min_pixels=3584, max_pixels=401408):
    """Native uint8 frames [T, H, W, 3] -> Qwen3-VL-sized uint8 frames."""
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    frames = np.asarray(frames)
    height, width = qwen3_frame_shape(frames.shape[1], frames.shape[2], frames.shape[0], min_pixels, max_pixels)
    video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    with torch.no_grad():
        video = TF.resize(video, [height, width], interpolation=InterpolationMode.BICUBIC, antialias=True)
    return np.ascontiguousarray(video.permute(0, 2, 3, 1).numpy())


def qwen3_timestamps(frame_times):
    """One time per temporal patch: mean of its first and last frame (the last frame repeats to fill a patch)."""
    times = [float(t) for t in frame_times]
    if len(times) % QWEN3_TEMPORAL_PATCH:
        times.extend(times[-1] for _ in range(QWEN3_TEMPORAL_PATCH - len(times) % QWEN3_TEMPORAL_PATCH))
    return [(times[i] + times[i + QWEN3_TEMPORAL_PATCH - 1]) / 2 for i in range(0, len(times), QWEN3_TEMPORAL_PATCH)]


def qwen3_expand_prompt(prompt, timestamps, tokens_per_patch):
    """Replace the single video placeholder as Qwen3VLProcessor does."""
    if prompt.count(VIDEO_PLACEHOLDER) != 1:
        raise ValueError("the prompt must contain exactly one video placeholder")
    groups = "".join(f"<{t:.1f} seconds>" + "<|vision_start|>" + "<|video_pad|>" * tokens_per_patch + "<|vision_end|>"
                     for t in timestamps)
    return prompt.replace(VIDEO_PLACEHOLDER, groups, 1)
