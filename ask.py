"""Ask from the terminal: python ask.py "What is our maternity leave policy?" """
import sys

from rag.graph import build_graph, describe_step
from rag.llm import LLM, LLMError
from rag.store import VectorStore


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print(__doc__)
        return 2
    final = {}
    try:
        llm = LLM()
        store = VectorStore()
        for name, error in store.sync().errors.items():
            print(f"Skipped {name}: {error}", file=sys.stderr)
        for step in build_graph(llm, store).stream({"message": question}, stream_mode="updates"):
            for node, update in step.items():
                print(f"  - {describe_step(node, update)}")
                final.update(update)
    except LLMError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"\n{final['answer']}")
    if final["sources"]:
        print("\nSources:")
        for s in final["sources"]:
            print(f"  [{s['number']}] {s['source']}" + (f" ({s['location']})" if s["location"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
