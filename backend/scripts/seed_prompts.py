"""Publish the prompts in app/core/prompts.py to Opik."""

import argparse

from opik import Opik

from app.core.prompts import (
    PROMPT_SPECS,
    RAG_PROMPT_NAME,
    ROUTE_PROMPT_NAME,
    SEARCH_EXPANSION_PROMPT_NAME,
)

PROMPT_METADATA = {
    RAG_PROMPT_NAME: "Generate an answer from retrieved passages.",
    SEARCH_EXPANSION_PROMPT_NAME: "Extract search terms and generate query variants.",
    ROUTE_PROMPT_NAME: "Choose retrieval, conversation history or chitchat.",
}


def _to_mustache(system: str, human: str) -> str:
    """Convert LangChain placeholders to Opik mustache placeholders."""

    def s(t: str) -> str:
        for var in ("context", "question", "history_context"):
            t = t.replace("{" + var + "}", "{{" + var + "}}")
        return t

    return f"system:\n{s(system)}\n\nuser:\n{s(human)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--commit",
        action="store_true",
        help="print each prompt's latest commit id after seeding",
    )
    args = parser.parse_args()

    client = Opik()
    for name, system_text, human_template in PROMPT_SPECS:
        client.create_prompt(
            name=name,
            prompt=_to_mustache(system_text, human_template),
            metadata={
                "description": PROMPT_METADATA[name],
                "source": "app/core/prompts.py",
            },
        )
        print(f"Seeded prompt '{name}' to Opik.")
        if args.commit:
            stored = client.get_prompt(name)
            print(f"  latest commit: {stored.commit}")
    print("Done.")


if __name__ == "__main__":
    main()
