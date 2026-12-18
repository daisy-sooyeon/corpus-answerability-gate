import os
import time
import yaml
from typing import List, Tuple
from .base import BaseInferenceClient

try:
    import openai
    import anthropic
    from google import genai
except ImportError:
    pass # Dependencies will be required at runtime

class ClosedAPIClient(BaseInferenceClient):
    def __init__(self, model_name: str, api_type: str = "openai", config_path: str = "configs/inference_config.yaml"):
        """
        api_type: "openai", "anthropic", "gemini", or "deepseek"
        """
        super().__init__(model_name)
        self.api_type = api_type
        
        self.config = {}
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f).get("api", {})
                
        self.temperature = self.config.get("temperature", 0.0)
        self.max_tokens = self.config.get("max_tokens", 256)
        
        if api_type == "openai":
            self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif api_type == "deepseek":
            # DeepSeek uses OpenAI Python client SDK
            self.client = openai.OpenAI(
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com/v1"
            )
        elif api_type == "anthropic":
            self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif api_type == "gemini":
            self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        else:
            raise ValueError(f"Unknown api_type: {api_type}")

    def generate(self, prompt: str) -> Tuple[str, float]:
        start_time = time.time()
        max_retries = 8
        base_delay = 5
        
        for attempt in range(max_retries):
            try:
                if self.api_type in ["openai", "deepseek"]:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens
                    )
                    generated_text = response.choices[0].message.content
                    
                elif self.api_type == "anthropic":
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    generated_text = response.content[0].text
                    
                elif self.api_type == "gemini":
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=genai.types.GenerateContentConfig(
                            temperature=self.temperature,
                            max_output_tokens=self.max_tokens,
                        )
                    )
                    generated_text = response.text
                    
                end_time = time.time()
                return generated_text, end_time - start_time
                
            except Exception as e:
                error_str = str(e).lower()

                if "invalid model" in error_str or "invalid model id" in error_str:
                    raise ValueError(
                        f"Invalid model ID '{self.model_name}' for API type '{self.api_type}'. "
                        "Check your model string and account permissions. "
                        "Common OpenAI names: gpt-4o-mini, gpt-4o, gpt-3.5-turbo. "
                        f"Underlying error: {e}"
                    ) from e

                if "429" in error_str or "quota" in error_str or "resource_exhausted" in error_str:
                    delay = base_delay * (2 ** attempt)
                    print(f"\n[Rate Limit] API Quota exhausted. Retrying in {delay} seconds... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(delay)
                else:
                    # If it's a different error (e.g. invalid key, 400 bad request), crash immediately.
                    raise e
                    
        raise Exception(f"Failed to generate after {max_retries} attempts due to rate limits.")

    def generate_batch(self, prompts: List[str]) -> Tuple[List[str], List[float]]:
        # For typical API testing, sequential or multithreaded (ThreadPoolExecutor) is better.
        # We will do simple sequential here for baseline, scalable threaded logic can be added later.
        texts = []
        latencies = []
        for p in prompts:
            # simple retry mechanism could be added here
            t, l = self.generate(p)
            texts.append(t)
            latencies.append(l)
        return texts, latencies
