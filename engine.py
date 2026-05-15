"""
TF-IDF Search Engine — Core Implementation
All algorithms implemented manually without external ML/NLP libraries.
"""

import os
import math
import json
import re
import string
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import fitz


# Data Cleaning & Tokenization

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "up", "about", "into", "through", "during",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "shall", "can", "need", "dare", "ought", "used", "it", "its", "itself",
    "this", "that", "these", "those", "i", "me", "my", "myself", "we", "our",
    "ours", "ourselves", "you", "your", "yours", "yourself", "he", "him",
    "his", "himself", "she", "her", "hers", "herself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom", "when",
    "where", "why", "how", "all", "each", "every", "both", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "as", "also", "like", "well",
    "just", "if", "then", "because", "while", "although", "though",
    "since", "until", "unless", "however", "therefore", "thus", "hence",
    "s", "t", "don", "doesn", "isn", "aren", "wasn", "weren", "hasn",
    "haven", "hadn", "won", "wouldn", "couldn", "shouldn", "between",
    "over", "under", "again", "further", "any", "many", "much",
}


def clean_and_tokenize(text: str) -> list[str]:
    """
    Converts raw text into a clean list of tokens:
    1. Lowercase
    2. Remove punctuation
    3. Tokenize (split on whitespace)
    4. Remove stop words and empty tokens
    """
    # 1. Lowercase
    text = text.lower()
    # 2. Remove punctuation (replace with space to avoid merging words)
    text = re.sub(r"[^\w\s]", " ", text)
    # Remove standalone digits (optional — keeps content words only)
    text = re.sub(r"\b\d+\b", " ", text)
    # 3. Tokenize
    tokens = text.split()
    # 4. Filter stop words and short tokens
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return tokens


# Load Documents

def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def read_pdf(path):
    doc = fitz.open(path)
    return " ".join(page.get_text() for page in doc)

def read_epub(path):
    book = epub.read_epub(path)
    texts = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        texts.append(soup.get_text())
    return " ".join(texts)

def load_documents(folder_path: str) -> dict[str, str]:
    """Reads .txt, .pdf, and .epub files from a directory."""
    READERS = {
        ".txt":  read_txt,
        ".pdf":  read_pdf,
        ".epub": read_epub,
    }
    documents = {}
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Dataset folder not found: {folder_path}")
    for fname in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in READERS:
            fpath = os.path.join(folder_path, fname)
            try:
                documents[fname] = READERS[ext](fpath)
            except Exception as e:
                print(f"[warning] Could not read {fname}: {e}")
    if not documents:
        raise ValueError("No readable documents found in the dataset folder.")
    return documents


# Term Frequency (TF)

def compute_tf(tokens: list[str]) -> dict[str, float]:
    """
    TF(t, d) = (count of t in d) / (total tokens in d)
    Returns a dict of {term: tf_score}.
    """
    if not tokens:
        return {}
    count: dict[str, int] = {}
    for token in tokens:
        count[token] = count.get(token, 0) + 1
    total = len(tokens)
    return {term: freq / total for term, freq in count.items()}


# Inverse Document Frequency (IDF)

def compute_idf(tokenized_docs: dict[str, list[str]]) -> dict[str, float]:
    """
    IDF(t) = log((N + 1) / (df(t) + 1)) + 1   [smoothed]
    N = number of documents, df(t) = docs containing term t.
    Smoothing prevents division-by-zero and dampens extreme values.
    Returns {term: idf_score}.
    """
    N = len(tokenized_docs)
    df: dict[str, int] = {}
    for tokens in tokenized_docs.values():
        unique = set(tokens)
        for term in unique:
            df[term] = df.get(term, 0) + 1
    idf = {}
    for term, freq in df.items():
        idf[term] = math.log((N + 1) / (freq + 1)) + 1
    return idf


# TF-IDF Score

def compute_tfidf(tf: dict[str, float], idf: dict[str, float]) -> dict[str, float]:
    """
    TF-IDF(t, d) = TF(t, d) * IDF(t)
    Returns {term: tfidf_score} for a single document.
    """
    return {term: tf_score * idf.get(term, 0.0) for term, tf_score in tf.items()}


# Cosine Similarity

def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """
    Cosine similarity between two sparse TF-IDF vectors.
    cos(θ) = (A · B) / (|A| * |B|)
    Returns a float in [0, 1]. Returns 0 if either vector is empty.
    """
    # Dot product — only iterate over shared terms
    shared_terms = set(vec_a.keys()) & set(vec_b.keys())
    if not shared_terms:
        return 0.0

    dot_product = sum(vec_a[t] * vec_b[t] for t in shared_terms)

    magnitude_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    magnitude_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# Query Processing & Ranking

def process_query(query: str, idf: dict[str, float]) -> dict[str, float]:
    """
    Cleans the query with the same pipeline as the documents,
    then computes its TF-IDF vector using the corpus IDF.
    """
    tokens = clean_and_tokenize(query)
    if not tokens:
        return {}
    tf = compute_tf(tokens)
    return compute_tfidf(tf, idf)


def rank_documents(
    query_vector: dict[str, float],
    doc_tfidf: dict[str, dict[str, float]],
) -> list[dict]:
    """
    Computes cosine similarity between query and every document.
    Returns a list of dicts sorted by score descending:
      [{"doc": filename, "score": float}, ...]
    Only includes documents with score > 0.
    """
    results = []
    for doc_name, doc_vector in doc_tfidf.items():
        score = cosine_similarity(query_vector, doc_vector)
        if score > 0:
            results.append({"doc": doc_name, "score": round(score, 6)})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# System Integration: SearchEngine class

class SearchEngine:
    """
    Ties together all steps into a single object.
    Build the index once; query many times.
    """

    def __init__(self, dataset_folder: str):
        self.dataset_folder = dataset_folder
        self.raw_docs: dict[str, str] = {}
        self.tokenized_docs: dict[str, list[str]] = {}
        self.tf_scores: dict[str, dict[str, float]] = {}
        self.idf_scores: dict[str, float] = {}
        self.tfidf_scores: dict[str, dict[str, float]] = {}
        self.doc_stats: dict[str, dict] = {}
        self._built = False

    def build_index(self):
        """Load documents and compute the full TF-IDF index."""
        # Load
        self.raw_docs = load_documents(self.dataset_folder)

        # Clean & tokenize
        for doc, text in self.raw_docs.items():
            self.tokenized_docs[doc] = clean_and_tokenize(text)

        # TF per document
        for doc, tokens in self.tokenized_docs.items():
            self.tf_scores[doc] = compute_tf(tokens)

        # IDF across corpus
        self.idf_scores = compute_idf(self.tokenized_docs)

        # TF-IDF per document
        for doc, tf in self.tf_scores.items():
            self.tfidf_scores[doc] = compute_tfidf(tf, self.idf_scores)

        # Store per-doc stats for UI display
        for doc in self.raw_docs:
            self.doc_stats[doc] = {
                "total_tokens": len(self.tokenized_docs[doc]),
                "unique_terms": len(self.tf_scores[doc]),
                "char_count": len(self.raw_docs[doc]),
            }

        self._built = True

    def search(self, query: str) -> dict:
        """
        Process query and return ranked results with metadata.
        Handles edge cases: empty query, no results.
        """
        if not self._built:
            raise RuntimeError("Index not built. Call build_index() first.")

        # Edge case: empty or whitespace query
        query = query.strip()
        if not query:
            return {
                "query": query,
                "tokens": [],
                "results": [],
                "error": "Query is empty. Please enter a search term.",
            }

        # Process query
        query_tokens = clean_and_tokenize(query)

        # Edge case: query contains only stop words / punctuation
        if not query_tokens:
            return {
                "query": query,
                "tokens": [],
                "results": [],
                "error": "Query contains only stop words or punctuation. Try more specific terms.",
            }

        query_vector = process_query(query, self.idf_scores)

        # Edge case: all query terms unknown to the corpus
        if not query_vector:
            return {
                "query": query,
                "tokens": query_tokens,
                "results": [],
                "error": "No query terms found in the document collection.",
            }

        # Similarity + Ranking
        results = rank_documents(query_vector, self.tfidf_scores)

        # Attach document previews
        enriched = []
        for item in results:
            doc = item["doc"]
            enriched.append({
                "doc": doc,
                "score": item["score"],
                "preview": self.raw_docs[doc][:300].replace("\n", " "),
                "stats": self.doc_stats[doc],
            })

        return {
            "query": query,
            "tokens": query_tokens,
            "results": enriched,
            "error": None,
        }

    def get_index_stats(self) -> dict:
        """Return aggregate stats about the current index."""
        if not self._built:
            return {}
        return {
            "num_documents": len(self.raw_docs),
            "vocabulary_size": len(self.idf_scores),
            "documents": [
                {"name": doc, **stats}
                for doc, stats in self.doc_stats.items()
            ],
        }
