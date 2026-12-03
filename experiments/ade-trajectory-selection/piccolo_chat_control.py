"""Score the same gold-free trajectory projections using Qwen chat as a control."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from collect import MODEL_ID, local_server
from piccolo_audit import dump, load_cohorts, metrics, projected


def choose(endpoint, request):
    criteria = request["question"]["criteria"]
    prompt = (
        f"{request['question']['instructions']}\n\n{request['state']}\n\n"
        f"A: {criteria['A']}\nB: {criteria['B']}\n\nAnswer only A or B."
    )
    body = dump({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 3,
        "seed": 173,
        "grammar": 'root ::= "A" | "B"',
    })
    query = Request(endpoint, data=body, headers={"Content-Type": "application/json"})
    with urlopen(query, timeout=60) as response:
        payload = json.load(response)
    response = payload["choices"][0]["message"]["content"].strip()
    if response not in criteria:
        raise ValueError("Qwen choice response is outside the frozen A/B labels")
    return response


def run(args):
    cases = load_cohorts(args.experiment, args.old)
    args.output.mkdir(parents=True)
    decisions = []
    with local_server(args) as (endpoint, version):
        for case_id, entry, reference in cases:
            a = choose(endpoint, projected(case_id, entry, swap=False))
            b = choose(endpoint, projected(case_id, entry, swap=True))
            row = {
                "id": case_id,
                **reference,
                "single_order": "helpful" if a == "A" else "unhelpful",
                "swapped_order": "helpful" if b == "B" else "unhelpful",
            }
            decisions.append(row)
            print(case_id, row["reference"], row["single_order"], row["swapped_order"], flush=True)
    report = {
        "model": MODEL_ID,
        "runtime": version,
        "step_rows": len(decisions),
        "single_order": metrics(decisions, "single_order"),
        "swapped_order": metrics(decisions, "swapped_order"),
        "changed_decisions_under_permutation": sum(
            row["single_order"] != row["swapped_order"] for row in decisions
        ),
        "rows": decisions,
    }
    (args.output / "qwen-control.json").write_bytes(dump(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18371)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
