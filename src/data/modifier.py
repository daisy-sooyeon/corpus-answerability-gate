import random
from typing import List
from .schema import QASample


class ContextModifier:
    def __init__(self, samples: List[QASample], removal_ratio: float = 1.0,
                 seed: int = 42, mode: str = "passage"):
        """
        Builds the corpus-answerable / corpus-unanswerable split (Section 4.1.1).

        int(len(samples) * removal_ratio) samples are drawn with random.Random(seed) and made
        corpus-unanswerable: their supporting passages are removed from `context` and recorded in
        `banned_passages`, so they are absent from the target corpus. With removal_ratio=0.2 and
        1,000 samples this gives 800 answerable and 200 unanswerable instances.

        `mode` is kept for API compatibility; "passage" is the only behavior used.
        """
        if mode not in ("passage", "prelabeled"):
            raise ValueError(f"mode must be 'passage' or 'prelabeled', got {mode!r}")
        self.samples = samples
        self.removal_ratio = removal_ratio
        self.seed = seed
        self.mode = mode

    def modify(self) -> List[QASample]:
        n = len(self.samples)
        target_unans = int(n * self.removal_ratio)
        removed = set(random.Random(self.seed).sample(list(range(n)), min(target_unans, n)))

        modified_samples = []
        for i, sample in enumerate(self.samples):
            new_sample = sample.model_copy(deep=True)
            if i in removed:
                new_sample.context_removed = True
                for p in new_sample.context:
                    if p.is_supporting:
                        new_sample.banned_passages.append(p.text.strip())
                new_sample.context = [p for p in new_sample.context if not p.is_supporting]
            modified_samples.append(new_sample)
        return modified_samples
