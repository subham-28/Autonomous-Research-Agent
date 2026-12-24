# Deployment

## Streamlit Community Cloud

1. Deploy from this repository with main file path `main.py`.
2. In App settings → Secrets, add (see `.streamlit/secrets.toml.example`):

```toml
OPENROUTER_API_KEY = "your-key"
RESEARCH_LLM_MODEL = "z-ai/glm-5.3:free"
```

3. Reboot the app after changing secrets.

`config.py` reads environment variables first, then Streamlit Secrets, so the same code runs locally with `.env` and on Streamlit Cloud with Secrets.

## Free-model retirements

OpenRouter retires free models without notice. When that happens the app shows a "model was not found" message instead of a traceback. Fix: pick a current model id at https://openrouter.ai/models (filter: free), set `RESEARCH_LLM_MODEL` in Secrets, reboot. No code change needed.

Previous default `cohere/north-mini-code:free` was retired and returned 404 in December 2026; the default is now `z-ai/glm-5.3:free`.

## Local run

```bash
pip install -r requirements.txt
cp .env.example .env   # add OPENROUTER_API_KEY
streamlit run main.py
```
