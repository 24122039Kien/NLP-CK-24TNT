"""Prompts of the retrieval, summarisation and answering steps. Numbers refer to the reference paper, Appendix A."""

from __future__ import annotations

from typing import Sequence


def bullets(texts: Sequence[str]) -> str:
    return "\n".join(f"- {t}" for t in texts)


def option_lines(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def rewrite(question: str, options: dict[str, str]) -> str:
    """Question rewriting (Section 3). The paper prints no prompt for it, so this one is ours: a keyword
    query suits both BM25 and the PubMed search engine better than a full sentence."""
    return ("Rewrite the following medical question as a short search query for finding relevant passages in "
            "medical textbooks and PubMed. Keep the key medical terms, drop filler words, and do not answer the "
            "question. Reply with the query only, on one line.\n"
            f"Question: {question}\nAnswer Options: {option_lines(options)}\nSearch query:")


def hyde(question: str, options: dict[str, str]) -> str:
    """Prompt 3: the candidate answer with its explanation, added to the retrieval query."""
    return ("Consider the following question and answer options. Choose the correct response and explain your "
            f"decision.\nQuestion: {question}\nAnswer Options: {option_lines(options)}\nAnswer:")


def test_summary(question: str, claim: str, neighbours: Sequence[str]) -> str:
    """Prompt 4: the trial summary that re-ranks the claims of interest."""
    return (f"Question: {question}\n\nMain Claim: {claim}\n\n"
            f"Related Claims from Local Community:\n{bullets(neighbours) or '(none)'}\n\n"
            "Please provide a comprehensive analysis of how the main claim relates to the question, "
            "considering the context from related claims. Write one paragraph of at most 120 words.")


def layer_summary(claim: str, context: Sequence[str]) -> str:
    """Prompt 5, with a length limit. S3 and S4 both use it, so they differ only in the context."""
    return ("You are tasked with enriching and contextualizing claims using related information. "
            "Your goal is to create a comprehensive summary that:\n"
            "1. Preserves ALL important information from the original claims\n"
            "2. Integrates relevant context from related claims\n"
            "3. Makes implicit relationships explicit\n"
            "4. Filters out redundant or irrelevant information\n\n"
            "The following summaries provide relevant context. Each represents a claim that leads to or "
            f"supports the claim below:\n{bullets(context)}\n\n"
            f"The claim to contextualize is: {claim}\n\n"
            "Maintain factual accuracy without speculation: use only the information given above. "
            "Write one paragraph of at most 120 words, with no introduction.\n\nSummary:")


def compress(texts: Sequence[str]) -> str:
    """Summary of one KMeans cluster when the context is too long (Appendix A.5)."""
    return ("Summarize the following related statements into one paragraph of at most 120 words. Keep every "
            "distinct medical fact, remove repetition, and add nothing that is not stated.\n\n"
            f"{bullets(texts)}\n\nSummary:")


def answer(question: str, options: dict[str, str], context: str = "") -> str:
    """Prompt 7, with a fixed answer line in place of the paper's LLM-based answer extraction."""
    opts = "\n".join(f"({k}) {v}" for k, v in options.items())
    head = f"Contexts:\n{context}\n\n" if context else ""
    hint = ("Use the contexts when they are relevant; otherwise rely on your own medical knowledge. "
            if context else "")
    return (f"{head}Question: {question}\nAnswer Options:\n{opts}\n\n{hint}"
            f"Choose the single best option. Reply with one line only, in this form:\nAnswer: <{'/'.join(options)}>")
