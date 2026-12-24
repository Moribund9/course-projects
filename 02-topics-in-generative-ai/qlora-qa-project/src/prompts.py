"""Task-aware prompts shared by baseline, n-shot and SFT."""

SYSTEM_PROMPT = (
    "You are a careful short-answer assistant. Follow the task instruction and "
    "follow its required output format exactly."
)


def task_instruction(task: str) -> str:
    if task == "rag":
        return (
            "Answer using only the supplied context. Output only the shortest "
            "answer span, with no sentence or explanation. If unsupported, "
            "output exactly UNANSWERABLE."
        )
    if task == "math":
        return (
            "Solve the arithmetic problem. Write one compact equation without "
            "explanatory prose, check the arithmetic, then end with a separate "
            "line in the exact format FINAL: <number>."
        )
    if task == "qa":
        return (
            "Output only the shortest answer phrase or value, with no sentence "
            "or explanation."
        )
    raise ValueError(f"Unknown task: {task!r}")


def _example_text(example: dict[str, str]) -> str:
    context = example.get("Context", "") or ""
    if example["Task"] == "rag":
        user = f"Context:\n{context}\n\nQuestion:\n{example['Question']}"
    elif example["Task"] == "math":
        user = f"Problem:\n{example['Question']}"
    else:
        user = f"Question:\n{example['Question']}"
    return f"Example input:\n{user}\nExample final answer:\n{example['Answer']}"


def build_user_prompt(
    row: dict[str, str], examples: list[dict[str, str]] | None = None
) -> str:
    task = row["Task"]
    blocks = [task_instruction(task)]
    blocks.extend(_example_text(example) for example in (examples or []))
    context = row.get("Context", "") or ""
    if task == "rag":
        blocks.append(f"Context:\n{context}\n\nQuestion:\n{row['Question']}")
    elif task == "math":
        blocks.append(f"Problem:\n{row['Question']}")
    else:
        blocks.append(f"Question:\n{row['Question']}")
    blocks.append("Final answer:")
    return "\n\n".join(blocks)


def build_messages(
    row: dict[str, str], examples: list[dict[str, str]] | None = None
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(row, examples)},
    ]
