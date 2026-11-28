# Offline leakage audit

The existing embedding audit requires Roboflow access and a specific benchmark tag. A local SHA-256 pass provides a deterministic first check for exact copies without credentials or network access. Group by hash rather than comparing every pair; report only groups spanning multiple splits. Byte equality is not visual similarity. The regression suite uses synthetic files; no real dataset was accessed. Python execution was not verified in this run.
