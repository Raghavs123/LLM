"""Open-weight models running on your own machine with Hugging Face transformers.

This is the provider the numbers in reports/ were measured with: no API key, no quota.
The first call downloads the model (Qwen2.5-0.5B-Instruct ~1 GB, Qwen2.5-3B-Instruct ~6 GB);
set HF_HOME to put the download on a disk with space.

Decoding is greedy (do_sample=False), so the same prompt gives the same answer every time.
That makes results repeatable and lets the result cache reuse an answer safely.
"""

from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmrouter.llm.base import Reply


class LocalModel:
    def __init__(
        self, name: str, device: str = "cpu", threads: int | None = None, dtype: str = "bfloat16"
    ) -> None:
        self.name = name
        if threads:
            torch.set_num_threads(threads)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        # bfloat16 = the precision the Qwen weights are published in, and half the bytes of
        # float32. Generating text on a CPU is limited by memory speed (every new token reads
        # all the weights), so on the build laptop bfloat16 was 1.6x faster than float32.
        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype).to(device)
        self.model.eval()

    @torch.inference_mode()
    def chat(self, messages: list[dict], max_tokens: int) -> Reply:
        start = time.perf_counter()
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        out = self.model.generate(
            **ids,
            max_new_tokens=max_tokens,
            do_sample=False,  # greedy: repeatable answers
            temperature=None,  # unset the sampling defaults from generation_config.json
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new = out[0, ids["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        finished = bool(len(new)) and new[-1].item() in _stop_ids(self.tokenizer, self.model)
        return Reply(
            text=text,
            model=self.name,
            input_tokens=int(ids["input_ids"].shape[1]),
            output_tokens=int(len(new)),
            seconds=time.perf_counter() - start,
            finish="stop" if finished or len(new) < max_tokens else "length",
        )


def _stop_ids(tokenizer, model) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids
