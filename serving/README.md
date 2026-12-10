# serving

The HTTP service (milestone M7).

- FastAPI app: `POST /classify` (one or many messages) and `GET /health`.
- Micro-batcher: holds requests up to `max_batch_size` or `max_wait_ms`, then runs them as one batch.
- Confidence threshold (chosen on validation) sets `route` to `auto` or `review`.
- `Dockerfile` (CPU); CUDA image is a stretch.
- `loadtest/`: Locust scenarios; results go to `benchmarks/results/` with `"experiment": "loadtest"` and `"run_mode"` (`native` or `docker`). GPU load tests run natively in WSL2.

No code yet.
