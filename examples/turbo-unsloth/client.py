#!/usr/bin/env python3
"""Talk to TurboAgent in front of local Unsloth.

Unsloth itself stays on :8888. The layer is :8899 (TURBO_PORT).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_verifier.fine_grained_reward import load_dotenv  # noqa: E402

load_dotenv(str(ROOT))

MODEL = os.environ.get(
    "UNSLOTH_MODEL",
    "hotdogs/Ornith-1.0-9B-abliterated-fable-MTP-GGUF",
)
PORT = os.environ.get("TURBO_PORT", "8899")
# Client key is not checked by TurboAgent; Unsloth sees UNSLOTH_API_KEY from the proxy.
API_KEY = os.environ.get("UNSLOTH_API_KEY") or "sk-unsloth-YOUR_KEY"

client = OpenAI(
    base_url=f"http://127.0.0.1:{PORT}/v1",
    api_key=API_KEY,
)

response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "What is Unsloth?"}],
    temperature=0.7,
    top_p=0.8,
    max_tokens=1024,
    extra_body={
        "top_k": 20,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "enable_thinking": True,
        "enable_tools": True,
        "enabled_tools": ["web_search", "python", "terminal"],
    },
    stream=True,
)
for chunk in response:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
print()
