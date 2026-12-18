from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple

class BaseInferenceClient(ABC):
    def __init__(self, model_name: str):
        self.model_name = model_name
        
    @abstractmethod
    def generate(self, prompt: str) -> Tuple[str, float]:
        """
        Takes a single prompt string and returns the generated text and execution time (in seconds).
        """
        pass
        
    @abstractmethod
    def generate_batch(self, prompts: List[str]) -> Tuple[List[str], List[float]]:
        """
        Takes a list of prompts and returns the generated texts and execution times.
        """
        pass
