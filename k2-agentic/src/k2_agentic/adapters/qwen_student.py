"""Local Qwen3.5-0.8B ``StudentModel`` — real mean negative-log-likelihood.

Implements the Alg-9 ``H_M`` contract (:meth:`loss(prompt, response) -> float`)
with a real local model: tokenise ``prompt`` + ``response``, mask the prompt
tokens, and return the mean per-token negative log-likelihood over the
response span. This is NOT an LLM chat call — it is a local scorer, exactly as
the method requires (the student model evaluates its own per-token difficulty).

The checkpoint at ``papers/ToolACE/models/Qwen3.5-0.8B`` is a vision-language
arch (``Qwen3_5ForConditionalGeneration``). We drive its **text/language tower
only** (text inputs, no image parts): the loader tries the image-text-to-text
auto class, then at load time probes candidate forward targets
(top-level / ``language_model`` / ``text_model``) and keeps the first that
returns a ``loss`` for a text-only input.

``torch`` / ``transformers`` are imported lazily inside :meth:`_load` so this
module imports cleanly in environments without them (the rest of the package
never needs them).
"""

from __future__ import annotations

from typing import Any, Optional


class QwenStudentModel:
    """Alg-9 ``StudentModel`` backed by a local Qwen checkpoint."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cpu",
        dtype: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self._tok: Any = None
        self._model: Any = None
        self._lm: Any = None  # the text-LM forward target (probed)
        self._torch: Any = None
        self._load()

    def _load(self) -> None:
        import torch
        import transformers

        torch_dtype = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }.get(self.dtype, torch.float32)

        self._tok = transformers.AutoTokenizer.from_pretrained(self.model_path)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token

        model = None
        last_err: Optional[BaseException] = None
        for loader_name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        ):
            loader = getattr(transformers, loader_name, None)
            if loader is None:
                continue
            try:
                # transformers >=5 uses ``dtype``; older versions use ``torch_dtype``.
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
                f"QwenStudentModel: could not load checkpoint at "
                f"{self.model_path!r}; last error: {last_err}"
            )

        model.eval()
        try:
            model.to(self.device)
        except Exception:
            pass  # some device maps move params themselves
        self._model = model
        self._torch = torch

        # Probe candidate forward targets; keep the first that returns a loss
        # for a text-only input (so loss() never needs pixel_values).
        probe = self._tok("ping", return_tensors="pt").input_ids.to(self.device)
        candidates = [
            ("model", model),
            ("language_model", getattr(model, "language_model", None)),
            ("text_model", getattr(model, "text_model", None)),
        ]
        for _name, cand in candidates:
            if cand is None:
                continue
            try:
                with torch.no_grad():
                    out = cand(input_ids=probe, labels=probe)
                if getattr(out, "loss", None) is not None:
                    self._lm = cand
                    break
            except Exception:
                continue
        if self._lm is None:
            # Fall back to the top-level model; loss() computes NLL from logits.
            self._lm = model

    def loss(self, prompt: str, response: str) -> float:
        """Mean negative log-likelihood of ``response`` given ``prompt`` (Alg-9 H_M)."""
        torch = self._torch
        if not response:
            return 0.0
        prompt_ids = self._tok(prompt, add_special_tokens=False).input_ids
        resp_ids = self._tok(response, add_special_tokens=False).input_ids
        if not resp_ids:
            return 0.0
        ids = list(prompt_ids) + list(resp_ids)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        labels = input_ids.clone()
        labels[0, : len(prompt_ids)] = -100  # mask the prompt span
        with torch.no_grad():
            out = self._lm(input_ids=input_ids, labels=labels)
        loss_val = getattr(out, "loss", None)
        if loss_val is None:
            logits = out.logits[:, :-1, :]
            tgt = labels[:, 1:]
            loss_val = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt.reshape(-1),
                ignore_index=-100,
            )
        return float(loss_val.item())


__all__ = ["QwenStudentModel"]
