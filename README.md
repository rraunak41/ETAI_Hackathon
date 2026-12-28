# Plant operations search and evidence review

Find maintenance records across plant logs and inspect the passages behind an answer.
The app has two paths. The offline example uses exact terms on fictional logs.
The uploaded-file workflow uses dense retrieval and optional Groq generation.

## Quick demonstration

Install Streamlit, pandas and python-dotenv, then run `streamlit run app.py`.
Select **Try offline demo** in the sidebar. Search for **P-101 vibration**.
The shift log matches both terms. P-102 also mentions vibration, which explains
its lower ranking. Search for **WO-42** to trace one ticket across three entries.

## Search your own files

1. Install the full stack with `python -m pip install -r requirements.txt`.
   FastEmbed needs access to the MiniLM model on first use.
2. Optionally set GROQ_API_KEY in a local .env file for openai/gpt-oss-20b.
   Restart Streamlit after changing credentials.
3. With demo mode off, upload TXT, Markdown or CSV files and select **Index Uploaded Files**.
4. Compare one-file search with all-file search. Each Chroma index returns up to five
   passages. The app sorts the combined candidates by ascending distance and shows five.
   Distances are comparable because indexes use the same embedding model and metric.
5. Expand a source to inspect its text. Check numbered references in any generated answer.
   An unavailable index blocks generation to avoid interpreting partial results as complete.
6. Open the graph tab to explore heuristic relationships extracted with patterns and
   rendered with NetworkX and PyVis. The graph is separate from vector ranking.

## Limits and data handling

- Top results cannot establish whole-dataset counts. QA checks are heuristics.
  Verify claims against original records before making operational decisions.
- Generation and QA evaluation transmit excerpts to Groq. Use search-only mode for local retrieval.
- Saved indexes live under ~/.plant_ai_rag/sessions. A session URL grants access to its index.
  Use synthetic or public data on shared deployments. This prototype has no account authentication.
- Run `python -m unittest -v` for ranking, partial failure and offline interface tests.

[Hosted app](https://plant-ai-brain.onrender.com/) may run an earlier revision.
