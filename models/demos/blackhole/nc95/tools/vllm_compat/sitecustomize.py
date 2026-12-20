"""Installs the nc95 mistral_common grammar compat shim (nc95_mistral_compat.py) in every Python process of the nc95
vLLM server (API server, engine core, spawned workers). Only on PYTHONPATH when nc95_vllm_serve.sh runs with
NC95_VLLM_MISTRAL_COMPAT=1. A failure exits the process with 87 (site.py would print a plain exception and carry on;
SystemExit here becomes a fatal interpreter-init error)."""

import os
import sys

try:
    import nc95_mistral_compat as _compat

    _compat.install()
except Exception as e:  # noqa: BLE001 (anything here means the shim is wrong for this environment)
    sys.stderr.write(f"nc95 mistral compat shim: {type(e).__name__}: {e}\n")
    sys.stderr.flush()
    os._exit(87)
