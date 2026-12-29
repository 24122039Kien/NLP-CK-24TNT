"""Prompts for CLAIMS, indexed by their paper Appendix prompt numbers (Guan et al., ACL 2026).

Extraction prompts (Prompt 1, 2, 6) follow plan §3.1:
  * Pass 1 (Prompt 1 + inline triple): extract all atomic, self-contained medical claims AND
    one (SUBJECT, PREDICATE, OBJECT) triple per claim in a single generation.
  * Pass 2 (Prompt 2 + inline triple): find any claims missed in Pass 1 (or NO_ADDITIONAL_CLAIMS).
  * Fallback (Prompt 6): called only for claims whose inline triple failed to parse.
Summary judge prompts (Prompt 12, 13, 14) evaluate Source Diversity, Faithfulness and Relevancy.
"""

from __future__ import annotations

SYSTEM_EXTRACTOR = (
    "You are a precise biomedical information extraction assistant. "
    "Follow the output format strictly without extra commentary."
)

SYSTEM_JUDGE = (
    "You are a strict biomedical evaluation judge. "
    "Answer only 'Yes' or 'No' followed by a brief one-sentence justification."
)

# Paper Prompt 1 (adapted to emit inline SUBJECT/PREDICATE/OBJECT per plan §3.1)
PROMPT_1_EXTRACT = """Extract ALL factual claims from the following medical passage as independent, self-contained statements, and provide the single most important (SUBJECT, PREDICATE, OBJECT) triple for each claim.

Rules for every claim:
1. Atomic: split compound findings, measurements, or mechanisms into separate claims.
2. Self-contained: include all necessary context (disease, population, study condition, direction of effect, or statistical finding) so the claim is fully understandable without the original passage.
3. Explicit entities: avoid pronouns ("it", "they", "this study") and use full biomedical terms.
4. Triple: SUBJECT, PREDICATE, and OBJECT must be short phrases taken directly from the claim.

Output format — one claim per line, strictly:
CLAIM: <self-contained atomic claim> | SUBJECT: <subject> | PREDICATE: <predicate> | OBJECT: <object>

Example:
CLAIM: Early cast-related complaints predicted the development of complex regional pain syndrome. | SUBJECT: early cast-related complaints | PREDICATE: predict | OBJECT: development of complex regional pain syndrome

[Passage]
{passage}"""

# Paper Prompt 2 (find missed claims, emitting the same inline triple format)
PROMPT_2_MISSING = """Given the medical passage and the claims already extracted, extract any ADDITIONAL factual claims that were missed.
- Do NOT repeat, paraphrase, or modify claims already listed.
- Follow the exact same rules (atomic, self-contained, explicit entities) and output format:
  CLAIM: <self-contained atomic claim> | SUBJECT: <subject> | PREDICATE: <predicate> | OBJECT: <object>
- If all factual claims are already covered, output ONLY: NO_ADDITIONAL_CLAIMS

[Passage]
{passage}

[Already Extracted Claims]
{existing_claims}"""

# Paper Prompt 6 (standalone triple extraction fallback for malformed lines)
PROMPT_6_TRIPLE = """Given the following biomedical claim, identify the ONE most important relationship as a single triple.
Output ONLY three lines using content taken from the claim:
SUBJECT: <subject entity>
PREDICATE: <relation>
OBJECT: <object entity>

Example:
Claim: Early cast-related complaints predicted the development of complex regional pain syndrome.
SUBJECT: early cast-related complaints
PREDICATE: predict
OBJECT: development of complex regional pain syndrome

Claim: {claim}"""

# Paper Prompt 12: Source Diversity (does summary draw on document?)
PROMPT_12_SOURCE_DIVERSITY = """Determine whether the following biomedical summary uses or derives factual information from the given source document.
Answer 'Yes' if at least one factual point in the summary comes from the source document, otherwise answer 'No'.

[Source Document]
{document}

[Summary]
{summary}

Answer (Yes or No):"""

# Paper Prompt 13: Faithfulness (is summary claim supported by retrieved documents?)
PROMPT_13_FAITHFULNESS = """Determine whether the following claim from a generated summary is factually supported by the provided source documents without hallucination or contradiction.
Answer 'Yes' if the source documents support the claim, otherwise answer 'No'.

[Source Documents]
{documents}

[Summary Claim]
{claim}

Answer (Yes or No):"""

# Paper Prompt 14: Relevancy (is summary claim relevant to answering the question?)
PROMPT_14_RELEVANCY = """Determine whether the following summary statement is relevant and useful (directly or as a bridging fact) for answering the biomedical question.
Answer 'Yes' if relevant, otherwise answer 'No'.

[Question]
{question}

[Summary Statement]
{claim}

Answer (Yes or No):"""


def prompt_extract_pass1(passage: str) -> str:
    return PROMPT_1_EXTRACT.format(passage=passage.strip())


def prompt_extract_pass2(passage: str, existing_claims: list[str]) -> str:
    listed = "\n".join(f"- {c}" for c in existing_claims)
    return PROMPT_2_MISSING.format(passage=passage.strip(), existing_claims=listed)


def prompt_triple_fallback(claim: str) -> str:
    return PROMPT_6_TRIPLE.format(claim=claim.strip())


def prompt_source_diversity(document: str, summary: str) -> str:
    return PROMPT_12_SOURCE_DIVERSITY.format(document=document.strip(), summary=summary.strip())


def prompt_faithfulness(documents: str, claim: str) -> str:
    return PROMPT_13_FAITHFULNESS.format(documents=documents.strip(), claim=claim.strip())


def prompt_relevancy(question: str, claim: str) -> str:
    return PROMPT_14_RELEVANCY.format(question=question.strip(), claim=claim.strip())
