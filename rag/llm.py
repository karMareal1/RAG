"""Open-source LLM backends.

Primary target: **Mistral 7B Instruct**, 4-bit quantised, which fits comfortably
on a free Colab T4 (~4.5 GB VRAM).

Backends
--------
``transformers``  Hugging Face + bitsandbytes NF4.  The default on GPU.
``ollama``        A local ``ollama serve`` running ``mistral:7b``.
``echo``          No model at all - returns the retrieved context verbatim.
                  Used by the test suite and by CPU-only environments so the
                  rest of the pipeline can be exercised without a GPU.

``backend="auto"`` picks transformers when CUDA is visible, then Ollama if it is
reachable, then echo.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

from .config import LLMConfig, SETTINGS

log = logging.getLogger(__name__)


class BaseLLM:
    name = "base"

    def generate(self, prompt: str, **kwargs) -> str:  # pragma: no cover
        raise NotImplementedError


class EchoLLM(BaseLLM):
    """Deterministic stand-in used when no model is available.

    It performs the extractive part of the job - surfacing the most relevant
    sentences with their citation tags - so the UI, retrieval and citation
    plumbing can be validated end to end on CPU.
    """

    name = "echo (no LLM loaded)"

    def generate(self, prompt: str, **kwargs) -> str:
        context = prompt.split("CONTEXT:", 1)[-1].split("QUESTION:", 1)[0]
        question = prompt.split("QUESTION:", 1)[-1].split("\n", 1)[0].strip()
        keywords = {
            w.lower()
            for w in re.findall(r"[A-Za-z]{4,}", question)
        }
        picked = []
        current_tag = "S1"
        for block in context.split("\n\n---\n\n"):
            tag_match = re.match(r"\[(S\d+)\]", block.strip())
            if tag_match:
                current_tag = tag_match.group(1)
            body = block.split("\n", 1)[-1]
            for sentence in re.split(r"(?<=[.!?])\s+", body):
                score = sum(1 for k in keywords if k in sentence.lower())
                if score:
                    picked.append((score, sentence.strip(), current_tag))
        picked.sort(key=lambda t: -t[0])
        if not picked:
            return "The provided documents do not contain enough information to answer that."
        lines = [f"{s} [{tag}]" for _, s, tag in picked[:3]]
        return " ".join(lines)


class OllamaLLM(BaseLLM):
    name = "ollama:mistral"

    def __init__(self, model: str = "mistral:7b", host: Optional[str] = None):
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.name = f"ollama:{model}"

    @staticmethod
    def available(host: Optional[str] = None) -> bool:
        import urllib.request

        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        try:
            with urllib.request.urlopen(f"{host}/api/tags", timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def generate(self, prompt: str, **kwargs) -> str:
        import json
        import urllib.request

        cfg = SETTINGS.llm
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": kwargs.get("temperature", cfg.temperature),
                    "top_p": kwargs.get("top_p", cfg.top_p),
                    "num_predict": kwargs.get("max_new_tokens", cfg.max_new_tokens),
                },
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read()).get("response", "").strip()


class MistralLLM(BaseLLM):
    """Mistral-7B-Instruct loaded in 4-bit NF4 via bitsandbytes."""

    def __init__(self, cfg: Optional[LLMConfig] = None):
        self.cfg = cfg or SETTINGS.llm
        self.model_id = self._resolve_model_id()
        self.name = f"transformers:{self.model_id}"
        self._tokenizer = None
        self._model = None

    def _resolve_model_id(self) -> str:
        # Use the official gated repo only when a token is present; otherwise
        # fall back to the ungated pre-quantised mirror so nobody has to wait
        # on a Hugging Face access request.
        if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
            return os.environ.get("RAG_MODEL_ID", self.cfg.gated_model_id)
        return os.environ.get("RAG_MODEL_ID", self.cfg.model_id)

    def load(self) -> "MistralLLM":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("loading %s ...", self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs = {"device_map": "auto"}
        if torch.cuda.is_available():
            kwargs["dtype"] = torch.float16
            if "bnb-4bit" not in self.model_id:
                # Quantise on the fly for the un-quantised official repo.
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
        else:  # pragma: no cover - very slow, but keeps CPU boxes usable
            kwargs["dtype"] = torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()
        return self

    def _format(self, prompt: str) -> str:
        # Mistral's instruct template has no system role, so the whole grounded
        # instruction goes in as a single user turn.
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate(self, prompt: str, **kwargs) -> str:
        import torch

        if self._model is None:
            self.load()

        text = self._format(prompt)
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=kwargs.get("max_new_tokens", self.cfg.max_new_tokens),
                temperature=max(kwargs.get("temperature", self.cfg.temperature), 1e-4),
                top_p=kwargs.get("top_p", self.cfg.top_p),
                repetition_penalty=self.cfg.repetition_penalty,
                do_sample=kwargs.get("temperature", self.cfg.temperature) > 0,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        completion = out[0][inputs["input_ids"].shape[-1]:]
        return self._tokenizer.decode(completion, skip_special_tokens=True).strip()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_llm(backend: Optional[str] = None, cfg: Optional[LLMConfig] = None) -> BaseLLM:
    cfg = cfg or SETTINGS.llm
    backend = (backend or cfg.backend or "auto").lower()

    if backend == "transformers":
        return MistralLLM(cfg)
    if backend == "ollama":
        return OllamaLLM()
    if backend == "echo":
        return EchoLLM()

    # auto
    if _cuda_available():
        return MistralLLM(cfg)
    if OllamaLLM.available():
        return OllamaLLM()
    log.warning("No GPU and no Ollama detected - falling back to the echo backend.")
    return EchoLLM()
