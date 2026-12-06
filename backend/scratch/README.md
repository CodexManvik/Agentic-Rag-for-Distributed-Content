Manual debugging scripts (not pytest tests). They need a running Ollama and/or
backend and are excluded from CI. Moved out of `backend/tests/` so `pytest` does
not collect them.
