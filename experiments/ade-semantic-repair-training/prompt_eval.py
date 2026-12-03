"""Evaluate a frozen adapter under matched direct and reasoning prompts."""

import time

import torch

from math_scoring import auxiliary_answer
from prepare import sha, wire

REASONED_SYSTEM = (
    "Solve the math problem. Show your reasoning, then put the final number "
    "on its own line in the form #### <number>."
)
MAX_TOKENS = 256
BATCH_SIZE = 32
SHORT_CAP = 48


def projection(tokenizer, system, heldout):
    prompts = [tokenizer.apply_chat_template([
        {"role": "system", "content": system}, {"role": "user", "content": row["question"]},
    ], tokenize=True, add_generation_prompt=True) for row in heldout]
    return prompts, sha(wire(prompts))


@torch.inference_mode()
def generate_audit(model, tokenizer, heldout, prompts, device, *, strict_parser):
    model.eval()
    end_ids = model.generation_config.eos_token_id
    ends = set(end_ids if isinstance(end_ids, list) else [end_ids])
    rows = []
    started = time.perf_counter()

    for offset in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[offset:offset + BATCH_SIZE]
        width = max(map(len, batch))
        mask = torch.tensor([[0] * (width - len(tokens)) + [1] * len(tokens) for tokens in batch],
                            device=device)
        ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(tokens)) + tokens for tokens in batch],
                           device=device)
        generated = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, use_cache=True,
                                   max_new_tokens=MAX_TOKENS, pad_token_id=tokenizer.pad_token_id,
                                   temperature=None, top_k=None, top_p=None)[:, width:].tolist()
        for row, output in zip(heldout[offset:offset + len(batch)], generated, strict=True):
            end = next((i for i, token in enumerate(output) if token in ends), len(output))
            terminated = end < len(output)
            content_ids = output[:end]
            text = tokenizer.decode(content_ids, skip_special_tokens=True)
            early_text = tokenizer.decode(content_ids[:SHORT_CAP], skip_special_tokens=True)
            strict = strict_parser(text)
            auxiliary = strict if strict is not None else auxiliary_answer(text)
            early = strict_parser(early_text)
            rows.append({"source_row": row["source_row"], "answer": row["answer"], "prediction": strict,
                         "correct": strict == row["answer"], "auxiliary_prediction": auxiliary,
                         "auxiliary_correct": auxiliary == row["answer"], "prefix_48_prediction": early,
                         "prefix_48_correct": early == row["answer"], "completion_tokens": end,
                         "terminated": terminated, "generated": text})
    elapsed = time.perf_counter() - started
    return rows, {"seconds": elapsed, "correct": sum(row["correct"] for row in rows),
                  "unparsed": sum(row["prediction"] is None for row in rows),
                  "auxiliary_correct": sum(row["auxiliary_correct"] for row in rows),
                  "auxiliary_unparsed": sum(row["auxiliary_prediction"] is None for row in rows),
                  "prefix_48_correct": sum(row["prefix_48_correct"] for row in rows),
                  "budget_exhausted": sum(not row["terminated"] for row in rows)}
