# TurboAgent + local Unsloth

Unsloth stays on **`:8888`**. TurboAgent cannot bind the same port, so the
layer listens on **`:8899`**.

```bash
# .env (gitignored) already has UNSLOTH_API_KEY / UNSLOTH_API_BASE
python scripts/run_turbo_unsloth.py
# another terminal:
python examples/turbo-unsloth/client.py
```

OpenAI client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8899/v1", api_key="sk-unsloth-…")
```

`extra_body` (`top_k`, `min_p`, `enable_thinking`, `enabled_tools`, …) is
forwarded to Unsloth. Stock `turbo-agent` drops it; the launcher patches that.

PPT verifier uses `OPENAI_BASE_URL` in `.env` (e.g. `deepseek-v4-flash` on
the custom provider), not the GGUF server. `--passthrough` skips the
tournament (N=1). Visualizer: http://127.0.0.1:8899/visualizer
