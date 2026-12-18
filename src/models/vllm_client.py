import time
import os
import yaml
from typing import List, Tuple
from .base import BaseInferenceClient

class VLLMClient(BaseInferenceClient):
    def __init__(self, model_name: str, config_path: str = "configs/inference_config.yaml"):
        super().__init__(model_name)
        config_path = os.environ.get("VLLM_CONFIG", config_path)
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError("Please install vllm: pip install vllm")
            
        config = {}
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = yaml.safe_load(f).get("vllm", {})

        tp_size = config.get("tensor_parallel_size", 1)
        gpu_util = config.get("gpu_memory_utilization", 0.9)
        max_tokens = config.get("max_tokens", 256)
        temperature = config.get("temperature", 0.0)
        seed = config.get("seed", 42)
        max_model_len = config.get("max_model_len", 4096)
        dtype = config.get("dtype", "auto")

        print(f"Loading vLLM model: {model_name} with TP={tp_size}, max_model_len={max_model_len}, dtype={dtype}")
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=tp_size, 
            gpu_memory_utilization=gpu_util, 
            trust_remote_code=True,
            max_model_len=max_model_len,
            dtype=dtype,
            # optional, e.g. when sharing the GPU (vLLM defaults otherwise)
            **{k: config[k] for k in ("max_num_seqs", "enforce_eager") if k in config}
        )

        self.max_model_len = max_model_len
        self.max_tokens = max_tokens
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.tokenizer = self.llm.get_tokenizer()

    def _truncate(self, prompt: str) -> str:
        """Truncate the prompt to max_model_len - max_tokens tokens (keeps the beginning)."""
        limit = self.max_model_len - self.max_tokens - 10  # 10-token margin
        token_ids = self.tokenizer.encode(prompt)
        if len(token_ids) <= limit:
            return prompt
        truncated = self.tokenizer.decode(token_ids[:limit], skip_special_tokens=True)
        print(f"[VLLMClient] Prompt truncated: {len(token_ids)} → {limit} tokens")
        return truncated

    def _to_messages(self, prompt: str) -> List[dict]:
        return [{"role": "user", "content": self._truncate(prompt)}]

    def generate(self, prompt: str) -> Tuple[str, float]:
        start_time = time.time()
        outputs = self.llm.chat(
            [self._to_messages(prompt)],
            self.sampling_params,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        end_time = time.time()
        generated_text = outputs[0].outputs[0].text
        return generated_text, end_time - start_time

    def generate_batch(self, prompts: List[str], chunk_size: int = 500) -> Tuple[List[str], List[float]]:
        all_texts = []
        total_time = 0.0
        for i in range(0, len(prompts), chunk_size):
            chunk = prompts[i:i + chunk_size]
            messages_list = [self._to_messages(p) for p in chunk]
            start_time = time.time()
            outputs = self.llm.chat(
                messages_list,
                self.sampling_params,
                use_tqdm=True,
                chat_template_kwargs={"enable_thinking": False},
            )
            total_time += time.time() - start_time
            all_texts.extend(output.outputs[0].text for output in outputs)
            print(f"[vLLM] Chunk {i // chunk_size + 1}/{(len(prompts) - 1) // chunk_size + 1} done")

        avg_latency = total_time / len(prompts) if len(prompts) > 0 else 0.0
        return all_texts, [avg_latency] * len(prompts)
