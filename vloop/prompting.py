"""Prompts, answer templates and answer parsing used in VLoop's training and evaluation."""
from __future__ import annotations

import re

LATENT_START = "<|video_latent_start|>"
LATENT_END = "<|video_latent_end|>"
INSTRUCTION_MULTIPLE_CHOICE = "Give the final answer as the option letter in \\boxed{}."
ANSWER_PREFIX = "\nFinal answer: "
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def option_letters(options):
    """Letters declared by options written as "A. text", "B) text" or "C: text"."""
    labels = []
    for option in options:
        match = re.match(r"^\s*([A-Z])[.):]\s*", str(option))
        if match is None:
            raise ValueError(f"options must start with a letter label such as 'A. ': {option!r}")
        labels.append(match.group(1))
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("option letters must be nonempty and unique")
    return labels


def label_options(options):
    """Add "A. ", "B. ", ... to options that carry no letter label."""
    try:
        option_letters(options)
        return list(options)
    except ValueError:
        if len(options) > len(LETTERS):
            raise
        return [f"{LETTERS[i]}. {str(text).strip()}" for i, text in enumerate(options)]


def first_valid_box(text, labels):
    """The first complete \\boxed{X} whose letter is one of the offered options, else None."""
    return next((letter for letter in re.findall(r"\\boxed\s*\{\s*([A-Z])\s*\}", text) if letter in labels), None)


def user_text(question, options):
    """Question, options one per line, then the answer instruction."""
    if not options:
        raise ValueError("VLoop answers multiple-choice questions: pass the answer options")
    return question.strip() + "\n" + "\n".join(options) + "\n" + INSTRUCTION_MULTIPLE_CHOICE


def answer_templates(tokenizer, labels):
    """Token ids of "\\nFinal answer: \\boxed{X}<|im_end|>" for each offered letter, in sorted letter order.

    The gate reads the model's probability of each complete template. A question with a single option gets one
    stand-in letter after it, which is scored and dropped, so every question reads the same answer prefix.
    """
    labels = sorted(labels)
    scored = list(labels)
    if len(scored) == 1:
        scored.append(next(c for c in LETTERS if c not in labels))
    ids = [tokenizer(ANSWER_PREFIX + "\\boxed{" + label + "}<|im_end|>", add_special_tokens=False)["input_ids"]
           for label in scored]
    if len({len(x) for x in ids}) != 1 or any(x[-1] != tokenizer.convert_tokens_to_ids("<|im_end|>") for x in ids):
        raise ValueError("answer templates must have equal length and end in <|im_end|>")
    return labels, ids
