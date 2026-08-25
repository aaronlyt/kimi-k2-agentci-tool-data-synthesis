"""Local NLL difficulty scoring — ToolACE Eq.(1) as the canonical semantics.

``H_M(x, y) = -(1/n_y) * sum_i log p(t_i | x, t_<i)`` — the mean per-token
negative log-likelihood of the response under a LOCAL causal LM (never via
API). This module merges the two historical implementations: the ToolACE
``sdg/complexity.compute_complexity_loss`` (canonical Eq.1: chat-template
rendering, single-string tokenization, response-span slicing, per-token
logprob floor) with the k2 ``adapters/qwen_student.QwenStudentModel``
loader probing (vision-language checkpoints driven through their text
tower).

``torch`` / ``transformers`` are imported lazily inside :meth:`_load` so
this module imports cleanly without them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Union

#: Per-token log-prob clamp (ToolACE ``LOGPROB_FLOOR``): guards against a
#: single OOV / very-low-prob token dominating the mean.
LOGPROB_FLOOR: float = -50.0

Prompt = Union[str, list[dict[str, Any]]]


class BaseNLLErrorScorer(ABC):
    """The ``H_M`` contract: ``loss(prompt, response) -> float | None``.

    Returns ``None`` when the response tokenizes to zero tokens (Eq. 1 is
    undefined there; the caller skips the sample — ToolACE Step C4
    boundary).
    """

    @abstractmethod
    def loss(self, prompt: Prompt, response: str) -> Optional[float]:
        """Return ``H_M(prompt, response)`` (Eq.1), or ``None`` if undefined."""


def _render_prompt_text(tokenizer: Any, prompt: Prompt) -> str:
    """Render the prompt into the chat-template-aware text the model scores.

    A list of ``{"role", "content"}`` messages is rendered with
    ``apply_chat_template(..., add_generation_prompt=True,
    enable_thinking=False)`` so the appended response is scored as the
    assistant's turn; a raw string is returned unchanged.
    """
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        rendered = tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return str(rendered)
    return str(prompt)


class LocalCausalLMNLLScorer(BaseNLLErrorScorer):
    """Eq.(1) via a local ``transformers`` causal LM checkpoint.

    Loader probing: tries ``AutoModelForCausalLM`` first (the common case),
    then vision-language auto classes (a VL checkpoint is driven through
    its text tower), and probes candidate forward targets
    (top-level / ``language_model`` / ``text_model``) so :meth:`loss` never
    needs ``pixel_values``.
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cpu",
        dtype: Optional[str] = None,
        logprob_floor: float = LOGPROB_FLOOR,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.logprob_floor = logprob_floor
        self._tok: Any = None
        self._lm: Any = None
        self._torch: Any = None
        self._load()

    def _load(self) -> None:
        import torch
        import transformers

        torch_dtype = {
            "float32": torch.float32, "fp32": torch.float32,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float16": torch.float16, "fp16": torch.float16,
        }.get(self.dtype, torch.float32)

        self._tok = transformers.AutoTokenizer.from_pretrained(self.model_path)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token

        model = None
        last_err: Optional[BaseException] = None
        for loader_name in (
            "AutoModelForCausalLM",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
        ):
            loader = getattr(transformers, loader_name, None)
            if loader is None:
                continue
            try:
                # transformers >=5 uses ``dtype``; older versions ``torch_dtype``.
                try:
                    model = loader.from_pretrained(
                        self.model_path, dtype=torch_dtype, low_cpu_mem_usage=True
                    )
                except TypeError:
                    model = loader.from_pretrained(
                        self.model_path, torch_dtype=torch_dtype, low_cpu_mem_usage=True
                    )
                last_err = None
                break
            except Exception as exc:  # loader mismatch — try the next
                last_err = exc
                model = None
        if model is None:
            raise RuntimeError(
                f"LocalCausalLMNLLScorer: could not load checkpoint at "
                f"{self.model_path!r}; last error: {last_err}"
            )

        model.eval()
        try:
            model.to(self.device)
        except Exception:
            pass  # some device maps move params themselves
        self._torch = torch

        # Probe forward targets; keep the first that returns a loss for a
        # text-only input (so loss() never needs pixel_values).
        probe = self._tok("ping", return_tensors="pt").input_ids.to(self.device)
        for cand in (model, getattr(model, "language_model", None),
                     getattr(model, "text_model", None)):
            if cand is None:
                continue
            try:
                with torch.no_grad():
                    out = cand(input_ids=probe, labels=probe)
                if getattr(out, "loss", None) is not None:
                    self._lm = cand
                    return
            except Exception:
                continue
        self._lm = model  # fallback; loss() computes NLL from logits

    def loss(self, prompt: Prompt, response: str) -> Optional[float]:
        """Eq.(1): mean negative log-likelihood of ``response`` given ``prompt``.

        The forward pass tokenizes the rendered ``prompt + response`` as ONE
        string and slices the response span, so the response tokens are
        exactly the tokens the model would have conditioned on. The logit
        row at position ``L_x + j - 1`` scores response token ``L_x + j``.
        """
        torch = self._torch
        if not response:
            return None
        prompt_text = _render_prompt_text(self._tok, prompt)
        prompt_ids = self._tok(prompt_text, return_tensors=None).input_ids
        full_ids = self._tok(prompt_text + response, return_tensors=None).input_ids
        L_x = len(prompt_ids)
        n_y = len(full_ids) - L_x
        if n_y <= 0:
            return None

        device = next(self._lm.parameters()).device
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = self._lm(input_ids=input_ids).logits  # (1, L_x + n_y, V)
        pred_rows = logits[0, L_x - 1 : L_x + n_y - 1, :]  # (n_y, V)
        log_probs = torch.nn.functional.log_softmax(pred_rows.float(), dim=-1)
        resp_ids = input_ids[0, L_x : L_x + n_y]  # (n_y,)
        gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)  # (n_y,)
        gathered = gathered.clamp(min=self.logprob_floor)
        return -(gathered.sum().item() / float(n_y))


__all__ = ["BaseNLLErrorScorer", "LocalCausalLMNLLScorer", "LOGPROB_FLOOR"]
