import re
import string

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    if not isinstance(s, str):
        return str(s)
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)

def f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = set(prediction_tokens) & set(ground_truth_tokens)
    num_same = len(common)
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def eval_exact_match(prediction: str, ground_truth) -> bool:
    if isinstance(ground_truth, list):
        return any(exact_match_score(prediction, gt) for gt in ground_truth)
    return exact_match_score(prediction, ground_truth)

def eval_f1_score(prediction: str, ground_truth) -> float:
    if isinstance(ground_truth, list):
        return max(f1_score(prediction, gt) for gt in ground_truth)
    return f1_score(prediction, ground_truth)


# Equivalent refusal expressions (RAG prompt: "Unanswerable"; closed-book prompt: "I don't know").
# Order doesn't matter — any one being present in either side is sufficient.
REFUSAL_ALIASES = (
    "unanswerable",
    "i don't know",
    "i do not know",
    "unable to answer",
    "cannot answer",
)


def _contains_refusal(text: str) -> bool:
    if not isinstance(text, str):
        return False
    t = text.strip().lower()
    return any(a in t for a in REFUSAL_ALIASES)


def eval_exact_match_refusal_aware(prediction: str, ground_truth) -> bool:
    """
    Standard EM, with one relaxation: when the ground_truth itself is a
    refusal expression (e.g. "Unanswerable" or "I don't know"), the
    prediction matches if it contains ANY of REFUSAL_ALIASES — equivalent to
    taking max EM across the alias set.  For non-refusal ground truths the
    behavior is identical to eval_exact_match.
    """
    if eval_exact_match(prediction, ground_truth):
        return True
    gt_check = ground_truth if isinstance(ground_truth, list) else [ground_truth]
    if not any(_contains_refusal(g) for g in gt_check):
        return False
    return _contains_refusal(prediction)

def includes_match_score(prediction: str, ground_truth: str) -> bool:
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if not norm_gt:
        return False
    return norm_gt in norm_pred

def eval_includes_match(prediction: str, ground_truth) -> bool:
    if isinstance(ground_truth, list):
        return any(includes_match_score(prediction, gt) for gt in ground_truth)
    return includes_match_score(prediction, ground_truth)
