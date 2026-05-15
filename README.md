# LEXIS — TF-IDF Search Engine

A fully hand-crafted document search engine built with **pure Python** (no ML or NLP libraries).  
Every algorithm — from tokenization to cosine similarity — is implemented from scratch.

---

## Project Structure

```
search_engine/
├── engine.py          ← Core TF-IDF logic (Steps 1–9)
├── server.py          ← HTTP server + JSON API (Step 10)
├── dataset/           ← Your document collection (.txt files)
│   ├── space_exploration.txt
│   ├── machine_learning.txt
│   ├── climate_change.txt
│   ├── ancient_history.txt
│   └── health_medicine.txt
├── static/
│   └── index.html     ← Web frontend (Step 10)
└── tests/
    └── test_engine.py ← Full test suite (Step 11)
```

---

## Quickstart

```bash
# 1. Run the search engine server
cd search_engine
python server.py

# 2. Open in your browser
open http://localhost:8080

# 3. Run tests
python tests/test_engine.py
```

---

## Algorithm Overview

### Step 1 — Document Loading
All `.txt` files in `dataset/` are loaded automatically.

### Step 2 — Data Cleaning
Each document is lowercased, stripped of punctuation, tokenized, and filtered for stop words.

### Step 3 — Term Frequency (TF)
```
TF(t, d) = count(t in d) / total_tokens(d)
```

### Step 4 — Inverse Document Frequency (IDF)
Smoothed IDF to avoid division by zero:
```
IDF(t) = log((N+1) / (df(t)+1)) + 1
```

### Step 5 — TF-IDF Score
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

### Step 6 — Query Processing
The query undergoes the same cleaning pipeline as the corpus documents.

### Step 7 — Cosine Similarity
```
cos(θ) = (A · B) / (|A| × |B|)
```
Computed as sparse dot product over shared terms for efficiency.

### Step 8 — Ranking
Documents are sorted by cosine similarity (descending). Zero-score documents are excluded.

### Step 9 — Integration
The `SearchEngine` class ties all steps together: `build_index()` once, `search(query)` many times.

### Step 10 — Web Interface
A minimal Python `HTTPServer` serves a dark-themed search UI at `http://localhost:8080`.

### Step 11 — Testing
50+ test cases covering all modules, edge cases, and real-dataset validation.

---

## Adding Documents
Drop any `.txt` files into the `dataset/` folder, then restart the server. The index is rebuilt automatically on startup.

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/search?q=<query>` | Search with a query string |
| `GET /api/stats` | Corpus and index statistics |
| `GET /` | Web frontend |
