"""End-to-end VLoop inference: video, question and answer options -> answer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import CONFIG_NAME, VLoopModel
from .prompting import label_options, option_letters, user_text
from .video import qwen3_expand_prompt, qwen3_resize, qwen3_timestamps, sample_frames


class VLoopPipeline:
    """Load once, then call with a video path and a question.

        vloop = VLoopPipeline.from_pretrained("jbistanbul/VLoop-7B")
        out = vloop("clip.mp4", "What does the person do after opening the fridge?",
                    ["Takes out milk", "Closes it", "Leaves the room", "Turns on the light"])
        out["prediction"], out["loops"], out["continue_probabilities"]
    """

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.video = model.config["video"]
        eos = processor.tokenizer.eos_token_id
        if eos != processor.tokenizer.convert_tokens_to_ids("<|im_end|>"):
            raise ValueError("VLoop answers end with <|im_end|>; the tokenizer's eos token differs")

    @classmethod
    def from_pretrained(cls, path, *, device="cuda", **kwargs):
        from transformers import AutoProcessor

        model = VLoopModel.from_pretrained(path, device=device, **kwargs)
        root = Path(path)
        if not (root / CONFIG_NAME).is_file():
            from huggingface_hub import snapshot_download
            root = Path(snapshot_download(str(path), **kwargs))
        return cls(model, AutoProcessor.from_pretrained(root))

    @property
    def device(self):
        return self.model.slot_seed.device

    def load_video(self, path, *, num_frames=None, start=None, end=None):
        """``(frames, fps, decoded_times)`` as in training and evaluation (frames already at the model's size)."""
        count = num_frames or self.video["num_frames"]
        if self.model.family == "qwen2_5_vl":
            return sample_frames(path, count, self.video["max_pixels"], start, end)
        frames, fps, times = sample_frames(path, count, start=start, end=end, resize=False)
        return qwen3_resize(frames, self.video["min_pixels"], self.video["max_pixels"]), fps, times

    def build_inputs(self, frames, fps, question, options, *, times=None):
        """Model inputs for frames from ``load_video``. Qwen3-VL also needs the frame ``times`` (seconds)."""
        messages = [{"role": "user", "content": [{"type": "video"},
                                                 {"type": "text", "text": user_text(question, options)}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.model.family == "qwen2_5_vl":
            inputs = self.processor(text=[prompt], videos=[frames], fps=fps, return_tensors="pt",
                                    min_pixels=self.video["min_pixels"], max_pixels=self.video["max_pixels"])
        else:
            if times is None:
                times = [(i + 0.5) / fps for i in range(len(frames))]
            video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
            encoded = self.processor.video_processor(videos=[video], do_resize=False, do_sample_frames=False,
                                                     return_tensors="pt")
            grid = encoded["video_grid_thw"]
            prompt = qwen3_expand_prompt(prompt, qwen3_timestamps(times), int(grid[0, 1] * grid[0, 2]) // 4)
            inputs = dict(self.processor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt"),
                          pixel_values_videos=encoded["pixel_values_videos"], video_grid_thw=grid)
        out = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                value = value.to(self.device)
                if key.startswith("pixel_values"):
                    value = value.to(torch.bfloat16)
            out[key] = value
        return out

    @torch.no_grad()
    def __call__(self, video, question, options, *, loops="adaptive", num_frames=None, start=None, end=None,
                 max_new_tokens=None):
        """Answer a multiple-choice question about ``video``.

        ``video``: a path, or ``(frames, fps)`` / ``(frames, fps, times)`` with uint8 [T, H, W, 3] frames already at
        the model's size (``load_video``). ``options``: the answer options ("A. ..." labels are added if missing).
        ``loops``: "adaptive" (the stop gate decides), a fixed number of extra loops 0, 1 or 2, or "all".
        """
        times = None
        if isinstance(video, (str, Path)):
            frames, fps, times = self.load_video(video, num_frames=num_frames, start=start, end=end)
        else:
            frames, fps = video[:2]
            times = video[2] if len(video) > 2 else None
        if not options:
            raise ValueError("VLoop answers multiple-choice questions: pass the answer options")
        options = label_options(options)
        labels = option_letters(options)
        if max_new_tokens is None:
            max_new_tokens = int(self.model.config["decoding"]["max_new_tokens"])
        inputs = self.build_inputs(frames, fps, question, options, times=times)
        return self.model.answer(inputs, tokenizer=self.processor.tokenizer, labels=labels, loops=loops,
                                 max_new_tokens=max_new_tokens)
