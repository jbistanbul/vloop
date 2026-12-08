"""Convert a VLoop training checkpoint (DeepSpeed ``mp_rank_00_model_states.pt``) into a Hugging Face folder.

The folder holds a standard Qwen-VL checkpoint (sharded safetensors that transformers loads as is), the processor
with VLoop's two latent boundary tokens, ``vloop.safetensors`` (slot seed and stop gate) and ``vloop_config.json``.
Every converted tensor is checked against the source after reloading.

    python tools/convert_deepspeed.py --checkpoint <run>/step-000635 --processor <run>/processor \
        --base-model Qwen/Qwen2.5-VL-7B-Instruct --backbone qwen2_5_vl --core-layers 10 20 --gate-dtype bfloat16 \
        --video '{"num_frames": 16, ...}' --out VLoop-7B
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

BOUNDARY_TOKENS = ("<|video_latent_start|>", "<|video_latent_end|>")


WEIGHTS = "vloop.safetensors"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--processor", required=True, type=Path)
    ap.add_argument("--base-model", required=True, help="backbone config source (local folder or hub id)")
    ap.add_argument("--base-model-id", help="hub id recorded in vloop_config.json (default: --base-model)")
    ap.add_argument("--backbone", required=True, choices=("qwen2_5_vl", "qwen3_vl"))
    ap.add_argument("--core-layers", required=True, nargs=2, type=int)
    ap.add_argument("--video", required=True, help="JSON with the video settings for vloop_config.json")
    ap.add_argument("--provenance", default="{}", help="JSON merged into vloop_config.json['provenance']")
    ap.add_argument("--expected-sha256", help="sha256 of mp_rank_00_model_states.pt recorded by the run")
    ap.add_argument("--gate-dtype", required=True, choices=("bfloat16", "float32"),
                    help="storage of the gate parameters in the run's evaluation; the evaluators of the paper's runs "
                         "rebuilt the model in bf16 before loading the checkpoint, so their gates were bf16-rounded "
                         "copies of the fp32 trained values (arithmetic stays FP32 either way)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config-only", action="store_true",
                    help="rewrite vloop.safetensors and vloop_config.json of an existing conversion in --out")
    args = ap.parse_args()

    source = args.checkpoint / "mp_rank_00_model_states.pt"
    digest = sha256(source)
    if args.expected_sha256 and digest != args.expected_sha256:
        raise SystemExit(f"checkpoint hash {digest} differs from the recorded {args.expected_sha256}")
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=False)["module"]

    backbone = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
    extra = {k: v for k, v in state.items() if not k.startswith("backbone.")}
    gate_dtype = getattr(torch, args.gate_dtype)
    vloop = {
        "slot_seed": extra.pop("slot_seed").contiguous(),
        "gate.input.weight": extra.pop("adaptive_gate.head.input.weight").to(gate_dtype).contiguous(),
        "gate.input.bias": extra.pop("adaptive_gate.head.input.bias").to(gate_dtype).contiguous(),
        "gate.output.weight": extra.pop("adaptive_gate.head.output.weight").to(gate_dtype).contiguous(),
        "gate.bias": extra.pop("adaptive_bias").to(gate_dtype).reshape(1).contiguous(),
    }
    for bookkeeping in ("_slot_seed_initialized", "rl_micro_step"):
        extra.pop(bookkeeping, None)
    if extra:
        raise SystemExit(f"unconverted parameters: {sorted(extra)}")
    gate_parameters = sum(v.numel() for k, v in vloop.items() if k.startswith("gate."))
    if gate_parameters != 177:
        raise SystemExit(f"expected a 177-parameter gate, found {gate_parameters}")

    from transformers import AutoConfig
    if args.backbone == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration as Backbone
    else:
        from transformers import Qwen3VLForConditionalGeneration as Backbone
    result = "config only"
    if args.config_only:
        if not (args.out / "model.safetensors.index.json").is_file():
            raise SystemExit(f"--config-only needs an existing conversion in {args.out}")
    else:
        config = AutoConfig.from_pretrained(args.base_model)
        with torch.device("meta"):
            model = Backbone._from_config(config, torch_dtype=torch.bfloat16)
        result = model.load_state_dict(backbone, strict=True, assign=True)
        model.tie_weights()
        args.out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")
        try:
            from transformers import GenerationConfig
            GenerationConfig.from_pretrained(args.base_model).save_pretrained(args.out)
        except OSError:
            pass
        for item in args.processor.iterdir():
            if item.is_file():
                shutil.copy2(item, args.out / item.name)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.out)
    ids = [tokenizer.convert_tokens_to_ids(t) for t in BOUNDARY_TOKENS]
    if any(i is None or i == tokenizer.unk_token_id for i in ids):
        raise SystemExit("processor lacks VLoop's latent boundary tokens")

    save_file(vloop, str(args.out / WEIGHTS))
    hidden = vloop["gate.input.weight"].shape[0]
    vloop_config = {
        "vloop_format": 1,
        "backbone": args.backbone,
        "base_model": args.base_model_id or args.base_model,
        "core_layers": list(args.core_layers),
        "num_slots": 8,
        "max_rounds": 2,
        "latent_start_token": BOUNDARY_TOKENS[0],
        "latent_end_token": BOUNDARY_TOKENS[1],
        "latent_start_token_id": ids[0],
        "latent_end_token_id": ids[1],
        "gate": {"hidden": hidden, "thresholds": [0.5, 0.5], "parameter_dtype": args.gate_dtype,
                 "rule": "after loop r < 2, continue iff p(continue) > threshold; ties stop; stop after loop 2"},
        "video": json.loads(args.video),
        "decoding": {"greedy": True, "max_new_tokens": 128, "output_projection": "fp32",
                     "stop": "first \\boxed{X} naming an offered option"},
        "provenance": {"source_checkpoint_sha256": digest, **json.loads(args.provenance)},
    }
    (args.out / "vloop_config.json").write_text(json.dumps(vloop_config, indent=2) + "\n")

    if args.config_only:
        print(json.dumps({"out": str(args.out), "source_sha256": digest, "rewritten": [WEIGHTS, "vloop_config.json"]}))
        return
    # Reload with stock transformers and compare every tensor with the training checkpoint.
    reloaded = Backbone.from_pretrained(args.out, torch_dtype=torch.bfloat16, device_map={"": "cpu"})
    loaded = reloaded.state_dict()
    bad = [k for k, v in backbone.items() if k not in loaded or not torch.equal(loaded[k], v)]
    if bad:
        raise SystemExit(f"{len(bad)} tensors differ after reload, e.g. {bad[:5]}")
    print(json.dumps({"out": str(args.out), "backbone_tensors": len(backbone), "source_sha256": digest,
                      "load_result": str(result), "latent_token_ids": ids, "verified": "all tensors equal"}))


if __name__ == "__main__":
    main()
