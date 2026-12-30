"""Prompts of all steps. Numbers refer to the reference paper, Appendix A."""

from __future__ import annotations

import json
from typing import Sequence


def bullets(texts: Sequence[str]) -> str:
    return "\n".join(f"- {t}" for t in texts)


def option_lines(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def translate(question: str, options: dict[str, str]) -> str:
    """VM14K extension. Only the stem and choices may go to the translator."""
    return ("Translate this Vietnamese medical exam item into English. Preserve each negation, number, "
            "unit, abbreviation and option label. Do not answer or explain. Return only a JSON object "
            "with the same keys and structure, translating the string values.\n"
            + json.dumps({"question": question, "options": options}, ensure_ascii=False))


def translate_field(text: str) -> str:
    return ("Translate this exam fragment from Vietnamese into English. Keep negations, numbers and units. "
            "Output only the translation without answering or explaining.\n" + text)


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


_EXTRACTOR = ("You are a precise biomedical information extraction assistant. "
              "Follow the output format strictly without extra commentary.\n\n")
_CLAIM_LINE = ("CLAIM: <self-contained atomic claim> | SUBJECT: <subject> | PREDICATE: <predicate> | "
               "OBJECT: <object>")


def extract_claims(passage: str) -> str:
    """Prompt 1, extended to give the triple of Prompt 6 on the same line, which saves one call per claim."""
    return (f"{_EXTRACTOR}Extract ALL factual claims from the following medical passage as independent, "
            "self-contained statements, and provide the single most important (SUBJECT, PREDICATE, OBJECT) triple "
            "for each claim.\n\n"
            "Rules for every claim:\n"
            "1. Atomic: split compound findings, measurements, or mechanisms into separate claims.\n"
            "2. Self-contained: include all necessary context (disease, population, study condition, direction of "
            "effect, or statistical finding) so the claim is fully understandable without the original passage.\n"
            '3. Explicit entities: avoid pronouns ("it", "they", "this study") and use full biomedical terms.\n'
            "4. Triple: SUBJECT, PREDICATE, and OBJECT must be short phrases taken directly from the claim.\n\n"
            f"Output format, one claim per line, strictly:\n{_CLAIM_LINE}\n\n"
            "Example:\nCLAIM: Early cast-related complaints predicted the development of complex regional pain "
            "syndrome. | SUBJECT: early cast-related complaints | PREDICATE: predict | OBJECT: development of "
            f"complex regional pain syndrome\n\n[Passage]\n{passage.strip()}")


def extract_again(passage: str) -> str:
    """Prompt 1 once more, for a passage whose first answer held no readable claim. Decoding is greedy, so the
    same prompt would mostly give the same answer."""
    return (f"{extract_claims(passage)}\n\n[Instruction]\nList the claims of the passage above now. "
            'Start every line with "CLAIM:".')


def missed_claims(passage: str, claims: Sequence[str]) -> str:
    """Prompt 2, with the output format of `extract_claims`."""
    return (f"{_EXTRACTOR}Given the medical passage and the claims already extracted, extract any ADDITIONAL "
            "factual claims that were missed.\n"
            "- Do NOT repeat, paraphrase, or modify claims already listed.\n"
            "- Follow the exact same rules (atomic, self-contained, explicit entities) and output format:\n"
            f"  {_CLAIM_LINE}\n"
            "- If all factual claims are already covered, output ONLY: NO_ADDITIONAL_CLAIMS\n\n"
            f"[Passage]\n{passage.strip()}\n\n[Already Extracted Claims]\n{bullets(claims)}")


def triple(claim: str) -> str:
    """Prompt 6, for a claim that came without a readable triple."""
    return (f"{_EXTRACTOR}Given the following biomedical claim, identify the ONE most important relationship as a "
            "single triple.\nOutput ONLY three lines using content taken from the claim:\n"
            "SUBJECT: <subject entity>\nPREDICATE: <relation>\nOBJECT: <object entity>\n\n"
            "Example:\nClaim: Early cast-related complaints predicted the development of complex regional pain "
            "syndrome.\nSUBJECT: early cast-related complaints\nPREDICATE: predict\n"
            f"OBJECT: development of complex regional pain syndrome\n\nClaim: {claim}")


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


_JUDGE = ("You are a strict biomedical evaluation judge. "
          "Answer only 'Yes' or 'No' followed by a brief one-sentence justification.\n\n")


def judge_source(document: str, summary: str) -> str:
    """Prompt 12, source diversity: does the summary draw on this passage?"""
    return (f"{_JUDGE}Determine whether the following biomedical summary uses or derives factual information from the "
            "given source document.\nAnswer 'Yes' if at least one factual point in the summary comes from the source "
            f"document, otherwise answer 'No'.\n\n[Source Document]\n{document}\n\n[Summary]\n{summary}\n\n"
            "Answer (Yes or No):")


def judge_faithful(documents: str, statement: str) -> str:
    """Prompt 13, faithfulness: do the passages support this statement of the summary?"""
    return (f"{_JUDGE}Determine whether the following claim from a generated summary is factually supported by the "
            "provided source documents without hallucination or contradiction.\nAnswer 'Yes' if the source documents "
            f"support the claim, otherwise answer 'No'.\n\n[Source Documents]\n{documents}\n\n[Summary Claim]\n"
            f"{statement}\n\nAnswer (Yes or No):")


def judge_relevant(question: str, statement: str) -> str:
    """Prompt 14, relevancy: does this statement help to answer the question?"""
    return (f"{_JUDGE}Determine whether the following summary statement is relevant and useful (directly or as a "
            "bridging fact) for answering the biomedical question.\nAnswer 'Yes' if relevant, otherwise answer 'No'."
            f"\n\n[Question]\n{question}\n\n[Summary Statement]\n{statement}\n\nAnswer (Yes or No):")
