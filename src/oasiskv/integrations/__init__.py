"""Serving-engine integrations shipped with BasinKV.

- `oasiskv.integrations.vllm`: vLLM V1 plugin (`OasisKVConnector`, Mode 2 attention backend).
- `oasiskv.integrations.sglang`: SGLang memory pool, coordinator, attention backend, draft ring.

Subpackages are not imported here, so `import oasiskv` never pulls in vLLM or SGLang code.
"""
