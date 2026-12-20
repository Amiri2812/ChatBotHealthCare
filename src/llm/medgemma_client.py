"""Optional local MedGemma text generation. Importing this module loads no weights."""
from threading import Lock

from src.common.config import Settings
from src.llm.local_backends import (
    LocalBackendSettings, generate_with_server, load_local_backend_settings,
)
from src.llm.base import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMUnavailableError,
)


class MedGemmaClient:
    def __init__(
        self, settings: Settings, backend_settings: LocalBackendSettings | None = None
    ) -> None:
        self.settings = settings
        self.backend_settings = backend_settings or load_local_backend_settings()
        self._runtime = None
        self._lock = Lock()

    def _load_model(self):
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError:
            raise LLMConfigurationError("Install the optional MedGemma dependencies") from None

        device = self.settings.medgemma_device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            device = "cuda:0"
        if device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit()):
            raise LLMConfigurationError("MedGemma device must be auto, cpu or cuda[:index]")
        if device.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise LLMUnavailableError("CUDA is unavailable")
            if int(device[5:]) >= torch.cuda.device_count():
                raise LLMConfigurationError("Requested CUDA device does not exist")
        dtype = torch.float32
        if device.startswith("cuda:"):
            with torch.cuda.device(device):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        options = {
            "local_files_only": self.settings.local_files_only,
            "token": self.settings.hf_token or None,
            "trust_remote_code": False,
        }
        try:
            processor = AutoProcessor.from_pretrained(self.settings.medgemma_model, **options)
            model = AutoModelForImageTextToText.from_pretrained(
                self.settings.medgemma_model,
                **options,
                torch_dtype=dtype,
                device_map={"": device},
                use_safetensors=True,
            )
            model.eval()
        except Exception:
            raise LLMUnavailableError(
                "MedGemma could not be loaded; check access, cache and memory"
            ) from None
        return torch, processor, model

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if not system_prompt.strip() or not user_prompt.strip():
            raise LLMGenerationError("System and user prompts must be non-empty")

        if self.backend_settings.backend != "transformers":
            return generate_with_server(
                self.backend_settings, self.settings,
                system_prompt=system_prompt, user_prompt=user_prompt,
            )

        # Serialize local inference and initialize once per client instance.
        with self._lock:
            if self._runtime is None:
                self._runtime = self._load_model()
            torch, processor, model = self._runtime
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
            ]
            try:
                inputs = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                ).to(model.device)
                input_length = inputs["input_ids"].shape[-1]
                options = {
                    "max_new_tokens": self.settings.max_output_tokens,
                    "do_sample": self.settings.temperature > 0,
                }
                if self.settings.temperature > 0:
                    options["temperature"] = self.settings.temperature
                with torch.inference_mode():
                    output = model.generate(**inputs, **options)
                # Decode only newly generated tokens to avoid echoing the prompt.
                text = processor.decode(output[0][input_length:], skip_special_tokens=True)
            except Exception:
                raise LLMGenerationError("MedGemma generation failed") from None
        if not isinstance(text, str) or not text.strip():
            raise LLMGenerationError("MedGemma returned no usable text")
        return text.strip()
