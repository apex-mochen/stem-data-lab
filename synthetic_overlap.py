"""Generate labeled overlap pairs from simple arithmetic programs."""

import random
import re


FAMILIES = {
    "inventory": {
        "formula": lambda a, b: a - b,
        "extra_sign": -1,
        "setup": "{name} had {a} {item} and sold {b} of them.",
        "rewrite": "{name} started with {a} {item}. A buyer took {b} from the stock.",
        "goal": "How many {item} are left?",
        "reworded_goal": "Find the number of {item} still in stock.",
        "extra": "A second buyer then took {c} more {item}.",
        "other_goal": "How many {item} did the buyer take?",
    },
    "money": {
        "formula": lambda a, b: a - b,
        "extra_sign": -1,
        "setup": "{name} saved {a} dollars and paid {b} dollars for supplies.",
        "rewrite": "The budget was {a} dollars. {name} used {b} of those dollars for materials.",
        "goal": "How much money remains?",
        "reworded_goal": "Find the dollars left over.",
        "extra": "{name} also paid {c} dollars in taxes.",
        "other_goal": "What did the supplies cost?",
    },
    "joining": {
        "formula": lambda a, b: a + b,
        "setup": "{name} stacked {a} {item} before lunch and added {b} more after lunch.",
        "rewrite": "{name} put a morning set of {a} {item} with an afternoon set of {b}.",
        "goal": "How many {item} are in the stack?",
        "reworded_goal": "Calculate the combined number of {item}.",
        "extra": "Someone gave {name} another {c} {item} for the stack.",
        "other_goal": "How many {item} were added in the afternoon?",
    },
    "packing": {
        "formula": lambda a, b: a * b,
        "setup": "{name} packed {a} boxes with {b} {item} in each box.",
        "rewrite": "Every box that {name} filled holds {b} {item}. There are {a} filled boxes.",
        "goal": "How many {item} did the boxes contain altogether?",
        "reworded_goal": "What is the combined count of {item} across the filled boxes?",
        "extra": "A loose set of {c} {item} is added to the shipment.",
        "other_goal": "How many {item} were in an individual box?",
    },
}

NAMES = ("Alex", "Ari", "Cora", "Dara", "Ellis", "Imani", "Kai", "Mina", "Nico", "Ren")
OBJECTS = ("books", "cards", "cups", "apples", "beads", "stickers", "clips", "buttons")
QUANTITIES = ("two", "three", "four", "five", "six", "seven", "eight", "nine")
REWORD = {
    "bought": "purchased",
    "sold": "traded away",
    "costs": "is priced at",
    "remaining": "left over",
    "total": "combined",
    "spent": "paid",
    "children": "kids",
    "every": "each",
    "has": "possesses",
}


def synthetic_pairs(count: int, seed: int) -> tuple[list[str], list[tuple[int, bool, str, str]]]:
    rng = random.Random(seed)
    reference, queries = [], []
    seen = set()
    families = tuple(FAMILIES.values())
    for index in range(count):
        name, item = rng.choice(NAMES), rng.choice(OBJECTS)
        a, b, c = rng.randint(24, 98), rng.randint(4, 19), rng.randint(2, 4)
        family = families[index % len(families)]
        values = dict(name=name, item=item, a=a, b=b, c=c)
        setup, goal = family["setup"].format(**values), family["goal"].format(**values)
        question = f"{setup} {goal}"
        if question in seen:
            continue
        seen.add(question)
        source_id = len(reference)
        reference.append(question)
        formula = family["formula"]
        target = formula(a, b)
        extra = family["extra"].format(**values)
        distractor = rng.choice(
            (
                f"A neighboring shop has {c} damaged {item} that {name} did not buy.",
                f"{name} also counted {c} people in a different room.",
                f"A separate, unrelated order requested {c} repairs.",
            )
        )
        variants = (
            (
                "problem understanding",
                f'{family["rewrite"].format(**values)} {family["reworded_goal"].format(**values)}',
                target,
            ),
            ("distraction insertion", f"{setup} {distractor} {goal}", target),
            (
                "numerical substitution",
                f'{family["setup"].format(**{**values, "a": a + c})} {goal}',
                formula(a + c, b),
            ),
            (
                "adding operation",
                f"{setup} {extra} {goal}",
                target + family.get("extra_sign", 1) * c,
            ),
            ("reversing operation", f'{setup} {family["other_goal"].format(**values)}', b),
        )
        for kind, variant, answer in variants:
            equivalent = kind in ("problem understanding", "distraction insertion")
            if equivalent or answer != target:
                queries.append((source_id, equivalent, kind, variant))
    return reference, queries


def train_split_variants(questions, count, seed):
    """Generate contrast pairs using only questions from the official training split."""
    rng = random.Random(seed)
    reference, queries = [], []
    for question in rng.sample(questions, len(questions)):
        sentences = re.split(r"(?<=[.?!])\s+", question.strip())
        if len(sentences) < 2 or not sentences[-1].endswith("?"):
            continue
        setup, goal = " ".join(sentences[:-1]), sentences[-1]
        numbers = list(re.finditer(r"(?<![\d.,])\d+(?![\d.,])", setup))
        if not numbers or question in reference:
            continue
        source = len(reference)
        reference.append(question)
        value = rng.randrange(2, 10)
        amount = rng.choice((str(value), QUANTITIES[value - 2]))
        amount = rng.choice((amount, f"{amount} additional units"))
        match = rng.choice(numbers)
        swapped = setup[: match.start()] + str(int(match.group()) + value) + setup[match.end() :]
        rewritten = re.sub(
            r"[A-Za-z]+", lambda token: REWORD.get(token[0].lower(), token[0]), setup
        )
        if rewritten == setup:
            rewritten = re.sub(r"\b[2-9]\b", lambda token: QUANTITIES[int(token[0]) - 2], setup)
        if rewritten == setup:
            rewritten = "Consider the following situation. " + setup
        distractor = rng.choice(
            (
                f"An unrelated transaction involved {amount} elsewhere.",
                f"A different group reported {amount} on the previous day.",
                f"The note about {amount} concerned another case and can be ignored.",
                f"Someone recorded {amount} for a neighbor.",
            )
        )
        changed = rng.choice(
            (
                f"Before giving the result, add {amount} to the quantity being asked for.",
                f"The final requested quantity is then reduced by {amount}.",
                f"For this case, an extra {amount} must be included in the final count.",
                f"An adjustment of {amount} is added to the result for this question.",
            )
        )
        changed_goal = f"{goal[:-1]} after increasing that result by {amount}?"
        queries.extend(
            (
                (source, True, "problem understanding", f"{rewritten} {goal}"),
                (source, True, "distraction insertion", f"{setup} {distractor} {goal}"),
                (source, False, "numerical substitution", f"{swapped} {goal}"),
                (source, False, "adding operation", f"{setup} {changed} {goal}"),
                (source, False, "adding operation", f"{setup} {changed_goal}"),
            )
        )
        if len(reference) == count:
            break
    return reference, queries
