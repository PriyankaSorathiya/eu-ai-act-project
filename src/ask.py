"""Ask the EU AI Act & GDPR assistant a question from the command line.

Examples:
  python -m src.ask "Which AI practices are prohibited?"
  python -m src.ask "Wann muss ich personenbezogene Daten löschen?"
  python -m src.ask "What does Article 22 GDPR say?" --mode vector     (Step 4 search, for comparison)
  python -m src.ask "What are the fines?" --law GDPR
  python -m src.ask "Was ist ein KI-System?" --any-lang                 (search English and German texts)
  python -m src.ask "..." --no-cache                                    (always ask the LLM again)

Needs: Qdrant running (docker compose up -d) and Ollama running with the model pulled.
"""
import argparse

from src.assistant import Assistant
from src.config import RETRIEVAL_MODE


def main():
    parser = argparse.ArgumentParser(description="Ask about the EU AI Act and GDPR")
    parser.add_argument("question")
    parser.add_argument("--law", choices=["AI Act", "GDPR"], help="only search this law")
    parser.add_argument("--any-lang", action="store_true", help="search texts in both languages")
    parser.add_argument("--mode", choices=["vector", "hybrid", "rerank"], default=RETRIEVAL_MODE,
                        help="search method: vector (Step 4), hybrid or rerank (Step 5)")
    parser.add_argument("--provider", choices=["ollama", "azure", "openai_compatible"], help="which LLM (default: from .env)")
    parser.add_argument("--no-cache", action="store_true", help="don't use saved answers")
    args = parser.parse_args()

    print("Loading models ...")
    assistant = Assistant(mode=args.mode, provider=args.provider, use_cache=not args.no_cache)

    print(f"\nQuestion: {args.question}\n\nAnswer:")
    final = None
    for event in assistant.ask_stream(args.question, law=args.law, any_lang=args.any_lang):
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        else:
            final = event
    if final["status"] in ("blocked", "off_topic"):
        print(final["answer"], end="")

    if final["sources"]:
        print("\n\nSources:")
        for s in final["sources"]:
            print(f" {'*' if s['cited'] else ' '}[{s['number']}] {s['citation']}  (score {s['score']:.3f})")
        print(" (* = used in the answer)")

    print(f"\n\n{final['note']}")
    extra = []
    if final["pii_found"]:
        extra.append(f"personal data hidden: {', '.join(final['pii_found'])}")
    if final["cached"]:
        extra.append("answer from cache")
    timing = f"{final['seconds']} s"
    if "llm_seconds" in final:  # where did the time go?
        timing += f" (search {final['search_seconds']} s, LLM {final['llm_seconds']} s)"
    print(f"[status: {final['status']} | search: {final['mode']} | {final['llm']} | {timing} | "
          f"tokens in/out: {final['input_tokens']}/{final['output_tokens']} | cost: ${final['cost_usd']}"
          + (" | " + " | ".join(extra) if extra else "") + "]")


if __name__ == "__main__":
    main()
