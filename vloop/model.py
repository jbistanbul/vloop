"""VLoop: looped latent reasoning for video on a Qwen-VL backbone.

Prompt layout (one video, batch size one)::

    [system, user turn up to the video] [video tokens] | <|vision_end|> question, options, instruction,
    <|im_end|> <|im_start|>assistant  <|video_latent_start|> s_1 ... s_M | <|video_latent_end|> answer ...
    \\______________ video prefix ______/ \\_____________________ looped segment ____________________/ \\_ answer _/

* The video prefix runs through every decoder layer once; its keys and values are shared by everything after it.
* The looped segment runs layers [0, a) once, then the core layers [a, b] once (loop 0) and again for each extra
  loop r = 1..R, each loop feeding its raw output back as the next loop's input and keeping its own key/value
  stream (every stream starts from the video prefix). Layers (b, L) and the final norm run once, on the last loop.
* The answer path (latent-end and answer tokens) runs every layer once, reading the final loop's streams in the
  core layers. The latent slots s_i start from one learned vector.
* After loops 0 and 1, the stop gate reads the model's distribution over the offered answers and decides whether
  to loop again (``vloop.gate``).
* Answers are greedy, with the output projection in FP32.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask

from .gate import StopGate, boundary_features, continues
from .positions import bind_time_aligned_positions
from .prompting import answer_templates, first_valid_box

CONFIG_NAME = "vloop_config.json"
WEIGHTS_NAME = "vloop.safetensors"
BACKBONES = ("qwen2_5_vl", "qwen3_vl")


def stable_attention():
    """The attention kernels VLoop was trained and evaluated with (flash, else math)."""
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])


@dataclass
class Prompt:
    embeddings: torch.Tensor          # [1, L, d], video features scattered in
    position_ids: torch.Tensor        # [3, 1, L] multimodal RoPE positions
    rope_delta: torch.Tensor          # offset of text positions after the prompt
    visual_mask: torch.Tensor         # [1, L] video placeholder positions
    deepstack: tuple = ()             # Qwen3-VL: per-level visual features added after the first layers


@dataclass
class Context:
    """Everything the next token needs: per-(layer, stream) keys/values, length so far and the last hidden state."""
    prompt: Prompt
    rounds: int
    offset: int
    kv: dict = field(default_factory=dict)
    hidden: torch.Tensor | None = None
    answer_mode: bool = False

    def clone(self):
        return Context(self.prompt, self.rounds, self.offset, dict(self.kv), self.hidden, self.answer_mode)


class VLoopModel(nn.Module):
    def __init__(self, backbone, config):
        super().__init__()
        if config["backbone"] not in BACKBONES:
            raise ValueError(f"unknown backbone {config['backbone']!r}")
        self.backbone = backbone
        self.config = config
        self.family = config["backbone"]
        self.core_layers = tuple(config["core_layers"])
        self.num_slots = int(config["num_slots"])
        self.max_rounds = int(config["max_rounds"])
        self.thresholds = [float(t) for t in config["gate"]["thresholds"]]
        if len(self.thresholds) != self.max_rounds:
            raise ValueError("one threshold per stopping decision")
        lm = self.language_model
        first, last = self.core_layers
        if not 0 <= first <= last < len(lm.layers):
            raise ValueError("invalid core layer range")
        hidden = lm.config.hidden_size
        self.slot_seed = nn.Parameter(torch.zeros(1, 1, hidden, dtype=lm.embed_tokens.weight.dtype,
                                                  device=lm.embed_tokens.weight.device), requires_grad=False)
        self.gate = StopGate(int(config["gate"]["hidden"])).to(lm.embed_tokens.weight.device)
        self.gate.requires_grad_(False)
        self.latent_start_id = int(config["latent_start_token_id"])
        self.latent_end_id = int(config["latent_end_token_id"])
        if self.family == "qwen2_5_vl":
            bind_time_aligned_positions(backbone.model)
            self.deepstack_layers = 0
        else:
            self.deepstack_layers = len(backbone.config.vision_config.deepstack_visual_indexes)
            if self.deepstack_layers > first:
                raise ValueError("the loop must start after every DeepStack layer")
        self._cache_argument = ("past_key_values" if "past_key_values" in
                                inspect.signature(lm.layers[0].forward).parameters else "past_key_value")
        self._fp32_head = None

    # ----- loading ----------------------------------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, path, *, device="cuda", dtype=torch.bfloat16, **kwargs):
        """Load a VLoop checkpoint folder or Hugging Face repo id (backbone weights + vloop.safetensors)."""
        from safetensors.torch import load_file

        root = Path(path)
        if not root.is_dir():
            from huggingface_hub import snapshot_download
            root = Path(snapshot_download(str(path), **kwargs))
        config = json.loads((root / CONFIG_NAME).read_text())
        if config["backbone"] == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration as Backbone
        else:
            from transformers import Qwen3VLForConditionalGeneration as Backbone
        backbone = Backbone.from_pretrained(root, torch_dtype=dtype, attn_implementation="sdpa",
                                             device_map={"": str(device)}).eval()
        # VLoop was trained and evaluated with every floating buffer in the backbone's dtype (DeepSpeed's bf16 mode
        # casts the rotary-position frequencies `inv_freq` too); stock loading keeps them in fp32, which shifts the
        # positions of video and text tokens slightly. Cast them to reproduce the trained model.
        if config.get("buffer_dtype", "bfloat16") == "bfloat16":
            backbone.to(torch.bfloat16)
        model = cls(backbone, config)
        state = load_file(str(root / WEIGHTS_NAME), device=str(device))
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("backbone.")]
        if missing or unexpected:
            raise ValueError(f"vloop weights do not match: missing {missing}, unexpected {unexpected}")
        return model.eval()

    @property
    def language_model(self):
        return self.backbone.model.language_model

    def _embed(self, ids):
        return self.backbone.get_input_embeddings()(ids)

    # ----- prompt -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prepare(self, inputs):
        """Embed the processor's inputs, encode the video once and compute the multimodal positions."""
        input_ids = inputs["input_ids"]
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("batch size one")
        config = self.backbone.config
        attention_mask = torch.ones_like(input_ids)
        embeddings = self._embed(input_ids)
        visual_mask = input_ids == config.video_token_id
        with stable_attention():
            features = self.backbone.model.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
        deepstack = ()
        if self.family == "qwen3_vl":
            features, deepstack = features
            deepstack = tuple(deepstack)
        video = torch.cat(list(features), dim=0).to(embeddings)
        if video.shape[0] != int(visual_mask.sum()) or not video.shape[0]:
            raise ValueError(f"video token/feature mismatch: {int(visual_mask.sum())} vs {video.shape[0]}")
        embeddings = embeddings.masked_scatter(visual_mask.unsqueeze(-1).expand_as(embeddings), video)
        if self.family == "qwen2_5_vl":
            positions, delta = self.backbone.model.get_rope_index(
                input_ids, video_grid_thw=inputs["video_grid_thw"],
                second_per_grid_ts=inputs.get("second_per_grid_ts"), attention_mask=attention_mask)
        else:
            positions, delta = self.backbone.model.get_rope_index(
                input_ids, image_grid_thw=None, video_grid_thw=inputs["video_grid_thw"], attention_mask=attention_mask)
        return Prompt(embeddings, positions, delta, visual_mask, deepstack)

    @staticmethod
    def _next_positions(prompt, offset, count):
        positions = torch.arange(offset, offset + count, device=prompt.embeddings.device)
        return (positions.view(1, 1, -1) + prompt.rope_delta.view(1, 1, 1)).expand(3, 1, -1)

    def _segments(self, prompt, input_ids):
        """Prompt plus latent-start, slots and latent-end; video-prefix end and looped-segment end."""
        boundaries = self._embed(torch.tensor([[self.latent_start_id, self.latent_end_id]],
                                              device=prompt.embeddings.device))
        x = torch.cat([prompt.embeddings, boundaries[:, :1], self.slot_seed.expand(1, self.num_slots, -1),
                       boundaries[:, 1:]], dim=1)
        positions = torch.cat([prompt.position_ids, self._next_positions(prompt, prompt.embeddings.shape[1],
                                                                          self.num_slots + 2)], dim=2)
        video = (input_ids[0] == self.backbone.config.video_token_id).nonzero()
        start = int(video.max()) + 1
        if not 0 < start < prompt.embeddings.shape[1]:
            raise ValueError("the prompt needs text after the video")
        return x, positions, start, x.shape[1] - 1

    # ----- decoder layers with explicit key/value streams -------------------------------------------------------
    def _call_layer(self, index, hidden, kv, mask, positions, cache_position, cos, sin):
        cache = DynamicCache()
        if kv is not None:
            cache.update(kv[0], kv[1], index)
        block = self.language_model.layers[index]
        with stable_attention():
            out = block(hidden, attention_mask=mask, position_ids=positions[0], use_cache=True,
                        cache_position=cache_position, position_embeddings=(cos, sin),
                        **{self._cache_argument: cache})
        out = out[0] if isinstance(out, tuple) else out
        return out, tuple(cache[index])

    def _mask(self, x, offset, reference, positions):
        n = x.shape[1]
        cache_position = torch.arange(offset, offset + n, device=x.device)
        past = None if reference is None else DynamicCache.from_legacy_cache((reference,))
        mask = create_causal_mask(config=self.language_model.config, input_embeds=x,
                                  attention_mask=torch.ones((x.shape[0], offset + n), dtype=torch.long,
                                                            device=x.device),
                                  cache_position=cache_position, past_key_values=past, position_ids=positions[0])
        if getattr(self.language_model, "has_sliding_layers", False):
            raise NotImplementedError("sliding-window attention layers are not supported")
        return mask, cache_position

    def _prefix(self, prompt, start):
        """Keys/values of the video prefix [0, start) in every layer (stream 0), DeepStack added once."""
        lm = self.language_model
        h = prompt.embeddings[:, :start]
        positions = prompt.position_ids[..., :start]
        mask, cache_position = self._mask(h, 0, None, positions)
        cos, sin = lm.rotary_emb(h, positions)
        visual = prompt.visual_mask[:, :start]
        if int(visual.sum()) != int(prompt.visual_mask.sum()):
            raise ValueError("every video token must lie in the video prefix")
        ctx = Context(prompt, 0, start)
        for index in range(len(lm.layers)):
            h, kv = self._call_layer(index, h, None, mask, positions, cache_position, cos, sin)
            ctx.kv[index, 0] = kv
            if index < len(prompt.deepstack):
                h = h.clone()
                h[visual, :] = h[visual, :] + prompt.deepstack[index].to(h.device, h.dtype)
        return ctx

    def _answer_block(self, ctx, x, positions):
        """Tokens after the looped segment: every layer once, reading and extending the final loop's streams."""
        lm = self.language_model
        first, last = self.core_layers
        streams = [(i, ctx.rounds if first <= i <= last else 0) for i in range(len(lm.layers))]
        reference = ctx.kv[streams[0]]
        if reference[0].shape[-2] != ctx.offset:
            raise RuntimeError("the key/value streams do not cover every processed token")
        mask, cache_position = self._mask(x, ctx.offset, reference, positions)
        cos, sin = lm.rotary_emb(x, positions)
        h, new = x, {}
        for key in streams:
            h, new[key] = self._call_layer(key[0], h, ctx.kv[key], mask, positions, cache_position, cos, sin)
        hidden = lm.norm(h)
        ctx.kv.update(new)
        ctx.offset += x.shape[1]
        ctx.hidden = hidden[:, -1:]
        return hidden

    # ----- loops ------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def iter_loops(self, inputs, prompt=None):
        """Yield ``(r, finish)`` after core loop r = 0..R; ``finish()`` builds the answer context for answering
        after loop r (coda, final norm and latent-end), without disturbing the following loops."""
        prompt = self.prepare(inputs) if prompt is None else prompt
        x, positions, start, end = self._segments(prompt, inputs["input_ids"])
        base = self._prefix(prompt, start)
        looped, loop_positions = x[:, start:end], positions[..., start:end]
        lm = self.language_model
        mask, cache_position = self._mask(looped, base.offset, base.kv[0, 0], loop_positions)
        cos, sin = lm.rotary_emb(looped, loop_positions)
        first, last = self.core_layers
        shared = {}

        def run(h, index, stream, store):
            key = (index, stream)
            read = base.kv[key] if key in base.kv else base.kv[index, 0]    # every loop starts from the prefix
            h, store[key] = self._call_layer(index, h, read, mask, loop_positions, cache_position, cos, sin)
            return h

        h = looped
        for i in range(first):
            h = run(h, i, 0, shared)
        for r in range(self.max_rounds + 1):
            for i in range(first, last + 1):
                h = run(h, i, r, shared)

            def finish(r=r, state=h, kv=dict(shared)):
                coda, tail = {}, state
                for i in range(last + 1, len(lm.layers)):
                    tail = run(tail, i, 0, coda)
                ctx = base.clone()
                ctx.rounds = r
                ctx.kv.update(kv)
                ctx.kv.update(coda)
                ctx.offset += looped.shape[1]
                ctx.hidden = lm.norm(tail)[:, -1:]
                ctx.answer_mode = True
                self._answer_block(ctx, x[:, end:], positions[..., end:])
                return ctx

            yield r, finish

    # ----- answers ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def option_logprobs(self, ctx, candidates):
        """Log-probability of each complete answer template [K] (rows of ``candidates`` [K, m], equal length)."""
        count, length = candidates.shape
        shared = 0
        while shared < length - 1 and bool((candidates[:, shared] == candidates[0, shared]).all()):
            shared += 1
        head = self.backbone.lm_head
        base = ctx.clone()
        total = 0.0
        if shared:
            total = head(base.hidden).float().log_softmax(-1)[0, -1, candidates[0, 0]]
            hidden = self._answer_block(base, self._embed(candidates[:1, :shared]),
                                        self._next_positions(base.prompt, base.offset, shared))
            if shared > 1:
                logp = head(hidden[:, :-1]).float().log_softmax(-1)
                total = total + logp[0, torch.arange(shared - 1, device=hidden.device), candidates[0, 1:shared]].sum()
        rest = candidates[:, shared:]
        total = total + head(base.hidden).float().log_softmax(-1)[0, -1, rest[:, 0]]
        if rest.shape[1] > 1:
            branch = base.clone()
            branch.kv = {key: (k.expand(count, *k.shape[1:]), v.expand(count, *v.shape[1:]))
                         for key, (k, v) in branch.kv.items()}
            positions = self._next_positions(branch.prompt, branch.offset, rest.shape[1] - 1).expand(
                3, count, rest.shape[1] - 1)
            hidden = self._answer_block(branch, self._embed(rest[:, :-1]), positions)
            logp = head(hidden).float().log_softmax(-1)
            total = total + logp.gather(-1, rest[:, 1:, None]).squeeze(-1).sum(-1)
        return total

    def continuation_logits(self, logp):
        """Gate logits for the reached boundaries from option log-probabilities [D, K]."""
        with torch.autocast(device_type=logp.device.type, enabled=False):
            return self.gate(boundary_features(logp))

    @torch.no_grad()
    def generate(self, ctx, *, tokenizer, labels, max_new_tokens=128):
        """Greedy answer from an answer context, stopping at the first \\boxed{X} naming an offered letter (or at
        end of turn). The hidden state and output weights are projected in FP32, as in the paper's evaluation."""
        weight = self.backbone.lm_head.weight.float()
        boundaries = [self.latent_start_id, self.latent_end_id]
        eos = tokenizer.eos_token_id
        ctx = ctx.clone()
        tokens, reason = [], "token_budget"
        for step in range(max_new_tokens):
            with torch.autocast(device_type=ctx.hidden.device.type, enabled=False):
                logits = F.linear(ctx.hidden[:, -1].float(), weight)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite answer logits")
            logits[..., boundaries] = -torch.inf
            token = int(logits.log_softmax(-1).argmax(-1).item())
            tokens.append(token)
            if token == eos:
                reason = "eos"
                break
            if first_valid_box(tokenizer.decode(tokens, skip_special_tokens=True), labels):
                reason = "first_valid_box"
                break
            if step + 1 < max_new_tokens:
                self._answer_block(ctx, self._embed(torch.tensor([[token]], device=ctx.hidden.device)),
                                   self._next_positions(ctx.prompt, ctx.offset, 1))
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        return dict(text=text, token_ids=tokens, stop_reason=reason)

    @torch.no_grad()
    def answer(self, inputs, *, tokenizer, labels, loops="adaptive", max_new_tokens=128):
        """Answer one prepared multiple-choice question; ``labels`` are the offered option letters.

        ``loops="adaptive"`` runs loop 0, then lets the stop gate decide after loops 0 and 1. An integer runs exactly
        that many extra loops; ``"all"`` answers after every loop count and also reports what the adaptive rule would
        choose (a diagnostic that runs every loop).
        """
        if not labels:
            raise ValueError("VLoop answers multiple-choice questions: pass the offered option letters")
        if loops not in ("adaptive", "all") and not (isinstance(loops, int) and 0 <= loops <= self.max_rounds):
            raise ValueError(f"loops must be 'adaptive', 'all' or 0..{self.max_rounds}")
        labels, ids = answer_templates(tokenizer, labels)
        candidates = torch.tensor(ids, device=inputs["input_ids"].device)
        offered = len(labels)
        result = dict(loops=None, continue_probabilities=[])
        reached, outputs = [], {}
        for r, finish in self.iter_loops(inputs):
            if loops == "adaptive":
                ctx = finish()
                if r == self.max_rounds:
                    break
                reached.append(self.option_logprobs(ctx, candidates)[:offered].float())
                p = float(self.continuation_logits(torch.stack(reached))[r].sigmoid())
                result["continue_probabilities"].append(p)
                if not continues(p, self.thresholds[r]):
                    break
            elif loops == "all":
                ctx = finish()
                outputs[r] = self.generate(ctx, tokenizer=tokenizer, labels=labels, max_new_tokens=max_new_tokens)
                outputs[r]["prediction"] = self._prediction(outputs[r], labels)
                if r < self.max_rounds:
                    reached.append(self.option_logprobs(ctx, candidates)[:offered].float())
            elif r == loops:
                ctx = finish()
                break
        if loops == "all":
            probabilities = self.continuation_logits(torch.stack(reached)).sigmoid().tolist()
            chosen = 0
            while chosen < self.max_rounds and continues(probabilities[chosen], self.thresholds[chosen]):
                chosen += 1
            result.update(per_loop=outputs, continue_probabilities=probabilities, loops=chosen, **outputs[chosen])
            return result
        out = self.generate(ctx, tokenizer=tokenizer, labels=labels, max_new_tokens=max_new_tokens)
        result.update(out, loops=r, prediction=self._prediction(out, labels))
        return result

    @staticmethod
    def _prediction(out, labels):
        if out["stop_reason"] == "token_budget":
            return None
        return first_valid_box(out["text"], labels)
