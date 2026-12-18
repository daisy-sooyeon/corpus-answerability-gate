"""
Cluster summaries for the GMM coverage baseline (Section 4.1.5, Appendix A.5.2).

Each mixture component is represented by the embedding of a one-sentence LLM summary of a few of
its questions instead of by its mean vector.
"""

PROMPT_TEMPLATE = """The following are representative passages or questions from a single cluster:

{samples}

Based on these examples, write a single sentence that describes what kinds of questions can be answered using information from this cluster. Be specific about the topic.
Start the sentence with: "This cluster can answer questions about"

Sentence:"""


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]) + "..."


def _clean(text: str) -> str:
    text = text.strip()
    for prefix in ["Sentence:", "sentence:"]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.split("\n")[0].strip()
