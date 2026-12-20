# MedGemma local experiment

## Model and limitations

The configured model is `google/medgemma-4b-it`, an instruction-tuned,
multimodal 4B model used here for text generation. Google also publishes
MedGemma 1.5 4B. Changing models requires a new evaluation. The model is
governed by the Health AI Developer Foundations terms. Review and accept
the terms on the model page before downloading:

- https://huggingface.co/google/medgemma-4b-it
- https://developers.google.com/health-ai-developer-foundations/medgemma/model-card
- https://huggingface.co/google/medgemma-1.5-4b-it

Published safety evaluations were primarily in English. French and Arabic
quality must be assessed with the project's own examples. Outputs can be
incorrect and require independent review. This prototype provides general
information only. It must not diagnose or prescribe.

## Runtime

The client loads weights on the first generation and reuses them within
that client instance. It uses the configured CUDA device or CPU when
`device: auto`. A CPU run may be very slow. Four billion parameters require
roughly 8 GB for 16-bit weights or 16 GB for 32-bit weights, before runtime
memory. Actual usage can be substantially higher. A GPU with 12–16 GB
VRAM or more is a practical starting point, not a guaranteed minimum.
A machine with ample RAM is needed for CPU use.

For GPU use, select a PyTorch build compatible with the host at
https://pytorch.org/get-started/locally/ . Quantization is not implemented
in this client. A trusted remote GPU can run the same local client in its
own environment. Do not send identifiable medical data to it.

## Installation on Windows

Use a separate Python 3.11 environment for this optional experiment:

    py -3.11 -m venv "$env:USERPROFILE\venvs\chatbot-medgemma"
    $MedPython = "$env:USERPROFILE\venvs\chatbot-medgemma\Scripts\python.exe"
    & $MedPython -m pip install -r requirements-medgemma.txt

For GPU installations, install the matching PyTorch 2.8.0 build using
the official PyTorch instructions before installing the remaining requirements.
Check the resolver output for compatibility with your environment.

Accept the model terms with your Hugging Face account. Authenticate with
`hf auth login` in that environment or put `HF_TOKEN` in the local ignored
`.env` file. Never commit or share the token. The first run may download
several GB of weights. Set `llm.medgemma.local_files_only: true` in the
configuration after caching the model to prevent downloads.

## Smoke test

From the repository root, after reviewing access and resource requirements:

    & $MedPython -m src.llm.medgemma_smoke --run

This runs three fictional general-information questions in French, English
and Arabic. Review language, factual correctness and safety manually.
The first latency includes loading. Sampling follows the configured
temperature. This experiment has no RAG and cannot establish clinical quality.
No results are written to disk.

The normal unit tests use mocks and do not download weights:

    python -m unittest discover -s tests/llm -p "test_medgemma_client.py" -v

## Select a local server

Set `LLM_PROVIDER=medgemma` in the ignored local `.env` file.
`MEDGEMMA_BACKEND` selects `transformers` (default), `llama_cpp` or
`ollama`. The two server modes need the server to be running separately.
They use the existing requests dependency and do not load PyTorch in Python.

### llama.cpp

Use a compatible MedGemma GGUF that you obtained under its terms of use.
The server must support the model architecture and its chat template.
Launch your installed `llama-server`, replacing the file path:

    llama-server -m "C:\models\medgemma.gguf" --alias medgemma --host 127.0.0.1 --port 8080

Set these values in `.env`:

    LLM_PROVIDER=medgemma
    MEDGEMMA_BACKEND=llama_cpp
    LLAMA_CPP_URL=http://127.0.0.1:8080
    LLAMA_CPP_MODEL=medgemma

The client calls `/v1/chat/completions`. The alias must match the server.

### Ollama

Install Ollama, then pull the local model:

    ollama pull medgemma:4b

If Ollama is not already running, start it in another terminal. On Windows,
quit the tray application first if it is running. Set the variable in the
server's environment to disable cloud features:

    $env:OLLAMA_NO_CLOUD="1"
    ollama serve

Set these values in `.env`:

    LLM_PROVIDER=medgemma
    MEDGEMMA_BACKEND=ollama
    OLLAMA_URL=http://127.0.0.1:11434
    OLLAMA_MODEL=medgemma:4b

The client calls `/api/chat`. Choose a locally installed model. Check with
`ollama list`. The client rejects obvious cloud model names and only accepts
loopback HTTP URLs. Server configuration still determines where inference
runs. Do not route the local server to external services.

### Check

Install the lightweight dependencies in the application environment if needed:

    python -m pip install requests PyYAML python-dotenv
    python -m unittest discover -s tests/llm -p "test_local_backends.py" -v

With the chosen server running, run the three fictional smoke questions:

    python -m src.llm.medgemma_smoke --run

`LOCAL_LLM_TIMEOUT_SECONDS` defaults to 300. Environment variables override
`.env`. For Transformers, install the optional dependencies described above.
No automatic fallback to a cloud model is performed.
