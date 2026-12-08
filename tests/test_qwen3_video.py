import pytest

from vloop.video import VIDEO_PLACEHOLDER, qwen3_expand_prompt, qwen3_timestamps


def test_qwen3_timestamps_and_prompt():
    assert qwen3_timestamps([0.5, 1.5, 2.5, 3.5]) == [1.0, 3.0]
    assert qwen3_timestamps([0.5, 1.5, 2.5]) == [1.0, 2.5]                # last frame repeats to fill a patch
    prompt = "<|im_start|>user\n" + VIDEO_PLACEHOLDER + "Q<|im_end|>"
    out = qwen3_expand_prompt(prompt, [1.0, 3.04], 2)
    assert out == ("<|im_start|>user\n<1.0 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
                   "<3.0 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>Q<|im_end|>")
    with pytest.raises(ValueError):
        qwen3_expand_prompt("no video", [1.0], 2)
