# JazzWorld Support Assistant (Multimodal RAG)

A Streamlit app that answers roaming support questions from text documents **and** images.

## What it does
- **Text RAG:** nine training documents (tariffs, partner networks, troubleshooting, FAQs, refund policy, general services) are split into chunks, embedded with Gemini embeddings and searched by similarity. The archived refund policy is excluded through metadata (`status = archived`).
- **OCR table:** the tariff table exists only as an image (`data/tariff_table.png`). Its text was extracted with OCR (`build_ocr.py` -> `data/ocr_tariff_rows.json`) and each row is searchable.
- **Metadata catalogue + image retrieval:** the troubleshooting diagram is described in `data/image_catalogue.json`. When a question matches that entry, the original diagram is retrieved and shown.
- **Multimodal answer:** retrieved text, the retrieved diagram and an optional customer billing screenshot are sent together to Gemini.
- **Traceability:** every answer lists the evidence chunks it used.

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | The application |
| `requirements.txt` | Dependencies |
| `build_ocr.py` | One-off OCR script that produced `data/ocr_tariff_rows.json` |
| `data/` | Text documents, three images, OCR output, image catalogue |
| `.streamlit/secrets.toml.example` | Template for the API key (never commit the real secrets file) |

## Run locally
```
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml` containing `GOOGLE_API_KEY = "your key"` (or a `.env` file containing `GOOGLE_API_KEY=your key`), then:
```
streamlit run streamlit_app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository.
2. At share.streamlit.io choose **Create app**, select the repository, branch `main` and main file `streamlit_app.py`.
3. Open **Advanced settings**, paste `GOOGLE_API_KEY = "your key"` into **Secrets**, and save.
4. Click **Deploy**.

## Configuration
- `GEMINI_MODEL` (optional secret): overrides the default model name if Google renames it.
- `APP_TITLE` at the top of `streamlit_app.py` renames the app.

All data in this project is fictional and used for training.
