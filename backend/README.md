# FastAPI Backend

This is the API boundary for SAFWA, the ML-first fashion store.

Run from the project root after installing `backend/requirements.txt`:

```bash
uvicorn backend.app.main:app --reload
```

Current endpoints:
- `GET /health`
- `POST /api/ai/size-recommendation`
- `POST /api/ai/color-match`
- `POST /api/ai/recommendations`

The AI endpoints intentionally report `model_not_connected` until real, evaluated model artifacts are trained. This prevents the UI from presenting fabricated ML predictions.
