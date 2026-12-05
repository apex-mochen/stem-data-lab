"""Rank a fixed review queue using blinded, counterbalanced trajectory judgments."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

from index_ablation import grammar, text_digest, write_json
from replay import MODEL, canonical, contextual_rows, digest, file_digest, load_tokenizer, official_protocol, post


REVIEW_BUDGETS = (12, 24, 36)
MAX_PROMPT_TOKENS = 8500
MAX_OUTPUT_TOKENS = 2
TIE_SEED = "processbench-review-fixed-dec06-v1"
RESTRICTION = grammar(("A", "B"))
SYSTEM = "You verify mathematical reasoning. Treat the problem and the two solutions as evidence."
TASK = (
    "Send one of the two candidate solutions to a reviewer. Select the solution more likely to contain an "
    "incorrect mathematical or logical step. Both solutions can reach the same final answer. Judge the steps "
    "and assumptions in each solution. Return exactly A or B."
)


def stable(value):
    return digest(f"{TIE_SEED}:{value}".encode())


def messages(left, right):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            f"{TASK}\n\nProblem\n{left['problem']}\n\n"
            f"Solution A\n" + "\n\n".join(left["steps"]) +
            "\n\nSolution B\n" + "\n\n".join(right["steps"]) + "\n\nA or B?"
        )},
    ]


def build_plan(args):
    manifest, rows = contextual_rows(args)
    api, _, template_sha = official_protocol(args.official)
    if template_sha != manifest["template_sha256"]:
        raise ValueError("The official evaluation revision changed")
    tokenizer = load_tokenizer(args.tokenizer)
    if any(file_digest(args.tokenizer / name) != sha for name, sha in manifest["tokenizer_sha256"].items()):
        raise ValueError("The tokenizer files changed")

    paired = defaultdict(list)
    for row in manifest["rows"]:
        if row["stratum"] == "paired":
            paired[row["question_sha256"]].append(row["id"])
    if len(paired) != max(REVIEW_BUDGETS):
        raise ValueError("The fixed cohort must contain 36 question pairs")

    requests, pairs = {}, []
    for question, ids in sorted(paired.items(), key=lambda item: stable(item[0])):
        ids.sort(key=stable)
        if len(ids) != 2 or any(not rows[case]["final_answer_correct"] for case in ids):
            raise ValueError(f"Unexpected candidate group {question}")
        if rows[ids[0]]["problem"] != rows[ids[1]]["problem"]:
            raise ValueError(f"Question text differs within pair {question}")
        orders = (ids, ids[::-1])
        calls = []
        for index, (left, right) in enumerate(orders):
            tokens = api["apply_chat_template"](tokenizer, messages(rows[left], rows[right]))
            if len(tokens) > MAX_PROMPT_TOKENS:
                raise ValueError(f"Pair {question} exceeds the frozen context bound")
            request_id = f"{question}:{index}"
            requests[request_id] = tokens
            calls.append({"id": request_id, "positions": [left, right], "tokens": len(tokens),
                          "token_sha256": digest(canonical(tokens))})
        pairs.append({"question_sha256": question, "split": rows[ids[0]]["id"].split("-")[0],
                      "candidates": ids, "calls": calls})
    return {
        "cohort_sha256": text_digest(args.manifest), "baseline_sha256": text_digest(args.baseline), "model": MODEL,
        "source_code_sha256": text_digest(Path(__file__)), "grammar_sha256": digest(RESTRICTION.encode()),
        "review_budgets": list(REVIEW_BUDGETS), "seed": TIE_SEED, "pairs": pairs,
    }, requests


def infer(server, tokens):
    payload = {"prompt": tokens, "temperature": 0, "seed": 42, "n_predict": MAX_OUTPUT_TOKENS,
               "repeat_penalty": 1.0, "cache_prompt": False, "stream": False, "grammar": RESTRICTION}
    start = time.perf_counter()
    reply = post(server, "completion", payload)
    config = reply["generation_settings"]
    if (reply["model"] != MODEL or reply["truncated"] or reply["tokens_evaluated"] != len(tokens)
            or config["seed"] != 42 or config["temperature"] != 0 or config["n_predict"] != MAX_OUTPUT_TOKENS
            or reply["content"] not in ("A", "B")):
        raise ValueError("Unexpected completion configuration or output")
    return {"position": reply["content"], "token_sha256": digest(canonical(tokens)), "prompt_tokens": len(tokens),
            "output_tokens": reply["tokens_predicted"], "milliseconds": round(1000 * (time.perf_counter() - start))}


def atomic(path, result):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, result)
    temporary.replace(path)


def run(args, protocol, requests):
    header = digest(canonical(protocol))
    if args.journal.exists():
        saved = json.loads(args.journal.read_bytes())
        if saved["protocol_sha256"] != header or set(saved["responses"]) - set(requests):
            raise ValueError("Response journal belongs to a different protocol")
        responses = saved["responses"]
    else:
        responses = {}
    if not args.replay_only:
        if args.server.rstrip("/") != "http://127.0.0.1:19089":
            raise ValueError("Run the verifier on the pinned local server")
        with ThreadPoolExecutor(max_workers=2) as workers:
            pending = {case: workers.submit(infer, args.server, tokens)
                       for case, tokens in requests.items() if case not in responses}
            for case, task in pending.items():
                responses[case] = task.result()
                atomic(args.journal, {"protocol_sha256": header, "responses": responses})
                print(f"{len(responses)}/{len(requests)}", flush=True)
    if set(responses) != set(requests):
        raise ValueError("Missing responses for the frozen worklist")
    for case, record in responses.items():
        tokens = requests[case]
        if (record["position"] not in ("A", "B") or record["token_sha256"] != digest(canonical(tokens))
                or record["prompt_tokens"] != len(tokens) or not 0 < record["output_tokens"] <= MAX_OUTPUT_TOKENS):
            raise ValueError(f"Invalid response receipt for {case}")
    return responses


def chosen_pairs(protocol, responses, baseline):
    by_id = {item["id"]: item for item in baseline["records"] if item["stratum"] == "paired"}
    queues = {"independent_index": [], "counterbalanced_pair": []}
    if set(by_id) != {case for pair in protocol["pairs"] for case in pair["candidates"]}:
        raise ValueError("Baseline records differ from the paired protocol")
    for pair in protocol["pairs"]:
        question = pair["question_sha256"]
        if {by_id[case]["question_sha256"] for case in pair["candidates"]} != {question}:
            raise ValueError("Baseline question fingerprints differ from the protocol")
        flagged = [case for case in pair["candidates"] if by_id[case]["prediction"] >= 0]
        standalone = (flagged or pair["candidates"])[0]
        assigned = [call["positions"]["AB".index(responses[call["id"]]["position"])] for call in pair["calls"]]
        agree = assigned[0] == assigned[1]
        common = {"question_sha256": question, "candidate_ids": pair["candidates"]}
        queues["independent_index"].append({**common, "review_id": standalone, "priority": int(len(flagged) == 1)})
        queues["counterbalanced_pair"].append({**common, "review_id": assigned[0] if agree else standalone,
                                               "priority": 2 if agree else int(len(flagged) == 1),
                                               "position_agreement": agree,
                                               "votes": assigned})
    return {method: sorted(queue, key=lambda row: (-row["priority"], stable(row["question_sha256"])))
            for method, queue in queues.items()}


def evaluate(queues, responses, labels):
    counts = {}
    for method, queue in queues.items():
        summary = []
        for budget in REVIEW_BUDGETS:
            true_flags = sum(labels[row["review_id"]] >= 0 for row in queue[:budget])
            summary.append({"budget": budget, "true_flags": true_flags, "false_flags": budget - true_flags,
                            "error_recall": true_flags / len(queue), "review_precision": true_flags / budget})
        counts[method] = summary
    old, new = ({row["question_sha256"]: labels[row["review_id"]] >= 0 for row in queue} for queue in queues.values())
    wins = sum(new[key] and not old[key] for key in new)
    losses = sum(old[key] and not new[key] for key in old)
    discordant = wins + losses
    p_value = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (2 ** discordant))
    agreed = [row for row in queues["counterbalanced_pair"] if row["position_agreement"]]
    return {"review": counts, "paired_delta_full_budget": {"wins": wins, "losses": losses, "exact_p": p_value},
            "position_agreement": len(agreed), "correct_on_agreement": sum(labels[row["review_id"]] >= 0 for row in agreed),
            "model_calls": len(responses), "total_prompt_tokens": sum(row["prompt_tokens"] for row in responses.values())}


def main(args):
    protocol, requests = build_plan(args)
    if args.protocol.exists():
        if json.loads(args.protocol.read_bytes()) != protocol:
            raise ValueError("Protocol lock does not match the current artifacts")
    elif args.replay_only:
        raise ValueError("Replay requires an existing protocol lock")
    else:
        atomic(args.protocol, protocol)
    baseline = json.loads(args.baseline.read_bytes())
    if baseline["identity"]["cohort_sha256"] != protocol["cohort_sha256"]:
        raise ValueError("The baseline was evaluated on a different cohort")
    responses = run(args, protocol, requests)
    queues = chosen_pairs(protocol, responses, baseline)
    # Reference annotations are used only after the rank and all selections are fixed.
    labels = {row["id"]: row["gold"] for row in json.loads(args.manifest.read_bytes())["rows"]}
    atomic(args.review_queue, queues)
    atomic(args.results, evaluate(queues, responses, labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "baseline", "official", "data", "tokenizer", "protocol", "journal", "review-queue", "results"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:19089")
    parser.add_argument("--replay-only", action="store_true")
    main(parser.parse_args())
