<div align="center">

# Thinking Deeper, Not Longer: Adaptive Looped Latent Reasoning for Video

Joungbin An, Mi Luo, Kristen Grauman

The University of Texas at Austin

[![arXiv](https://img.shields.io/badge/arXiv-2611.40542-b31b1b.svg)](https://arxiv.org/abs/2611.40542)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://vision.cs.utexas.edu/projects/vloop)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffc107.svg)](https://huggingface.co/jbistanbul)

</div>

<p align="center">
  <img src="assets/method.png" width="100%" alt="VLoop loops the question and latent slots through the middle layers over a video encoded once; ALDER trains answers at every depth and learns when to stop">
</p>

This repository contains the official implementation of **Thinking Deeper, Not Longer: Adaptive Looped Latent
Reasoning for Video**.

Recent video reasoning models think *longer*, either by generating textual rationales or by appending latent tokens
before they answer. **VLoop** instead thinks *deeper*. It forwards the video through the model once and repeatedly
loops the hidden states of the question and a few latent slots through its core layers, each time revisiting the
frames it has already encoded. Because only these few tokens are updated against the cached video, each additional
loop increases reasoning depth while adding only 1.2% to inference FLOPs. **ALDER** (Adaptive Loop-DEpth
Reinforcement) rewards correct answers at every reasoning depth and teaches the model when to think deeper.

## TODO

- [x] Initial code release
- [x] Model checkpoint release
- [ ] Training code release

## Installation

```bash
git clone https://github.com/jbistanbul/vloop.git
cd vloop
conda create -n vloop python=3.10 -y
conda activate vloop
pip install -e .
# VLoop-8B (Qwen3-VL) additionally uses Qwen's frame resizing:
pip install -e ".[qwen3]"
```

The code requires PyTorch 2.4 or later and `transformers` 4.54 to 4.57; we tested it with `transformers` 4.54.0 and
4.57.6 on NVIDIA H100 GPUs. Inference at 16 frames in bf16 uses about 20 GB of GPU memory for VLoop-7B and 24 GB for
VLoop-8B.

## Model Zoo

| Model | Base model | Checkpoint |
|---|---|---|
| VLoop-7B | Qwen2.5-VL-7B-Instruct | [jbistanbul/VLoop-7B](https://huggingface.co/jbistanbul/VLoop-7B) |
| VLoop-8B | Qwen3-VL-8B-Instruct | [jbistanbul/VLoop-8B](https://huggingface.co/jbistanbul/VLoop-8B) |

Greedy accuracy (%) with 16 frames, as reported in the paper:

| Model | MVBench | TempCompass | TVBench | VideoHolmes | NExT-QA | Video-MME | Avg. |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | 62.6 | 72.7 | 52.4 | 38.9 | 80.1 | 54.9 | 60.3 |
| **VLoop-7B** | **69.8** | **75.7** | **57.5** | **41.6** | **80.9** | **59.9** | **64.2** |
| Qwen3-VL-8B-Instruct | 66.2 | 76.5 | 56.8 | 40.1 | 81.0 | 60.9 | 63.6 |
| **VLoop-8B** | **70.0** | **79.1** | **61.9** | **47.4** | **82.9** | **62.1** | **67.2** |

Each checkpoint is a standard Qwen-VL folder plus `vloop.safetensors` (the learned latent-slot initialization and the
stop gate) and `vloop_config.json`.

> [!NOTE]
> Loading a checkpoint with `transformers` alone does not run VLoop. It runs the fine-tuned backbone as an ordinary
> Qwen-VL model, without the latent slots, the loop or the stop gate. Use this package to run VLoop.

## Quick Start

```python
from vloop import VLoopPipeline

vloop = VLoopPipeline.from_pretrained("jbistanbul/VLoop-7B")
out = vloop("video.mp4", "What does the person do right after opening the fridge?",
            ["Takes out milk", "Closes it", "Leaves the room", "Turns on the light"])
print(out["prediction"], out["loops"], out["continue_probabilities"])
```

`prediction` is the answer letter, `loops` the number of extra loops the stop gate chose (0 to 2), and
`continue_probabilities` the gate's outputs. Options without letter labels are labeled `A.`, `B.`, ... in order.

Command line:

```bash
vloop --model jbistanbul/VLoop-7B --video video.mp4 \
  --question "What does the person do right after opening the fridge?" \
  --options "Takes out milk" "Closes it" "Leaves the room" "Turns on the light"
```

### Options

| Argument | Description |
|---|---|
| `loops` | `"adaptive"` (default): the stop gate decides. `0`, `1` or `2`: a fixed number of extra loops. `"all"`: answers after every loop count and reports the adaptive choice. |
| `num_frames` | Number of sampled frames (default 16, as in training). The paper also reports 32 frames. |
| `start`, `end` | Restrict the input to a clip, in seconds. |
| `video` | A file path, or `(frames, fps)` / `(frames, fps, times)` with uint8 frames `[T, H, W, 3]` already resized for the model (see `VLoopPipeline.load_video`). |

## Evaluation

All results use greedy decoding with frames sampled uniformly over the video. Frames are resized to at most
256 × 28 × 28 pixels for VLoop-7B and 392 × 32 × 32 pixels for VLoop-8B; `VLoopPipeline` applies these settings by
default. For MVBench and TVBench, we use each benchmark's official frame indices.

## Citation

If you find this work useful, please cite:

```bibtex
@article{an2026vloop,
  title   = {Thinking Deeper, Not Longer: Adaptive Looped Latent Reasoning for Video},
  author  = {An, Joungbin and Luo, Mi and Grauman, Kristen},
  journal = {arXiv preprint arXiv:2611.40542},
  year    = {2026}
}
```

## Acknowledgements

VLoop is built upon [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
We thank the Qwen team for releasing their models and code.

## License

The code is released under the Apache-2.0 license. The models are fine-tuned from Qwen2.5-VL-7B-Instruct and
Qwen3-VL-8B-Instruct, both released under Apache-2.0.
