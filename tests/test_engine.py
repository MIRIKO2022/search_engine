"""
Test Suite for the TF-IDF Search Engine.
Tests every module layer: tokenizer, TF, IDF, TF-IDF, cosine similarity,
query processing, ranking, edge cases, and full integration.

Run with:
    python -m pytest tests/test_engine.py -v
  or simply:
    python tests/test_engine.py
"""

import sys
import os
import math
import tempfile

# Make sure the engine module is importable from the tests/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine import (
    clean_and_tokenize,
    compute_tf,
    compute_idf,
    compute_tfidf,
    cosine_similarity,
    process_query,
    rank_documents,
    load_documents,
    SearchEngine,
    STOP_WORDS,
)


# Helpers

PASS = "✅"
FAIL = "❌"
results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = ""):
    icon = PASS if condition else FAIL
    results.append((name, condition, detail))
    print(f"  {icon}  {name}" + (f"  [{detail}]" if detail else ""))


def section(title: str):
    print(f"\n{'─'*55}\n  {title}\n{'─'*55}")


# Tokenizer

def test_tokenizer():
    section("STEP 2 — Tokenizer / Cleaner")

    # Lowercase conversion
    tokens = clean_and_tokenize("Hello World PYTHON")
    check("Lowercase conversion", all(t == t.lower() for t in tokens),
          str(tokens))

    # Punctuation removal
    tokens = clean_and_tokenize("Hello, world! This is a test.")
    check("Punctuation removed", all(c.isalnum() or c == '_' for t in tokens for c in t),
          str(tokens))

    # Stop words removed
    tokens = clean_and_tokenize("the quick brown fox")
    check("Stop words filtered", "the" not in tokens,
          str(tokens))

    # Tokenization produces list
    tokens = clean_and_tokenize("machine learning algorithms")
    check("Returns a list", isinstance(tokens, list))
    check("Content words retained", "machine" in tokens and "learning" in tokens,
          str(tokens))

    # Empty string
    tokens = clean_and_tokenize("")
    check("Empty string → empty list", tokens == [], str(tokens))

    # All stop words
    tokens = clean_and_tokenize("the and or but")
    check("All stop words → empty list", tokens == [], str(tokens))

    # Punctuation only
    tokens = clean_and_tokenize("!!! ??? ,,, ...")
    check("Punctuation-only → empty list", tokens == [], str(tokens))

    # Mixed case and punctuation
    tokens = clean_and_tokenize("NASA's Apollo program!")
    check("Mixed input produces tokens", len(tokens) >= 2, str(tokens))


# 2. Term Frequency

def test_tf():
    section("STEP 3 — Term Frequency (TF)")

    tokens = ["dog", "cat", "dog", "bird", "dog"]
    tf = compute_tf(tokens)

    check("TF returns dict", isinstance(tf, dict))

    # dog appears 3/5 = 0.6
    check("TF value correct (dog=0.6)", abs(tf["dog"] - 0.6) < 1e-9,
          f"got {tf['dog']}")

    # cat appears 1/5 = 0.2
    check("TF value correct (cat=0.2)", abs(tf["cat"] - 0.2) < 1e-9,
          f"got {tf['cat']}")

    # All TF values sum to 1.0
    total = sum(tf.values())
    check("TF values sum to 1.0", abs(total - 1.0) < 1e-9, f"sum={total}")

    # Empty tokens
    tf_empty = compute_tf([])
    check("Empty token list → empty dict", tf_empty == {})

    # Single token
    tf_one = compute_tf(["python"])
    check("Single token TF = 1.0", abs(tf_one["python"] - 1.0) < 1e-9)


# 3. Inverse Document Frequency

def test_idf():
    section("STEP 4 — Inverse Document Frequency (IDF)")

    tokenized = {
        "doc1": ["python", "machine", "learning"],
        "doc2": ["python", "data", "science"],
        "doc3": ["java", "programming", "code"],
    }
    idf = compute_idf(tokenized)

    check("IDF returns dict", isinstance(idf, dict))

    # 'python' in 2/3 docs → lower IDF than 'java' in 1/3 docs
    check("Common term has lower IDF than rare term",
          idf["python"] < idf["java"],
          f"python={idf['python']:.4f}, java={idf['java']:.4f}")

    # All IDF values should be positive
    check("All IDF values positive", all(v > 0 for v in idf.values()))

    # Term in every doc still has positive IDF (smoothing)
    all_docs = {
        "a": ["common"],
        "b": ["common"],
        "c": ["common"],
    }
    idf2 = compute_idf(all_docs)
    check("Universal term has positive IDF (smoothing)", idf2["common"] > 0,
          f"idf={idf2['common']:.4f}")


# 4. TF-IDF Score

def test_tfidf():
    section("STEP 5 — TF-IDF Combination")

    tf = {"python": 0.5, "machine": 0.3, "learning": 0.2}
    idf = {"python": 2.0, "machine": 1.5, "learning": 1.0, "java": 3.0}
    tfidf = compute_tfidf(tf, idf)

    check("TF-IDF returns dict", isinstance(tfidf, dict))
    check("TF-IDF(python) = 0.5*2.0 = 1.0", abs(tfidf["python"] - 1.0) < 1e-9,
          f"got {tfidf['python']}")
    check("TF-IDF(machine) = 0.3*1.5 = 0.45", abs(tfidf["machine"] - 0.45) < 1e-9,
          f"got {tfidf['machine']}")
    # Term not in TF should not appear in result
    check("Terms not in TF absent from result", "java" not in tfidf)


# 5. Cosine Similarity

def test_cosine():
    section("STEP 7 — Cosine Similarity")

    # Identical vectors → 1.0
    v = {"a": 1.0, "b": 2.0}
    check("Identical vectors → 1.0", abs(cosine_similarity(v, v) - 1.0) < 1e-9)

    # Orthogonal vectors → 0.0
    v1 = {"a": 1.0}
    v2 = {"b": 1.0}
    check("Orthogonal vectors → 0.0", cosine_similarity(v1, v2) == 0.0)

    # Empty vector
    check("Empty vector → 0.0", cosine_similarity({}, {"a": 1.0}) == 0.0)

    # Value in [0, 1]
    v3 = {"x": 1.0, "y": 1.0}
    v4 = {"x": 1.0, "z": 1.0}
    sim = cosine_similarity(v3, v4)
    check("Similarity in [0, 1]", 0.0 <= sim <= 1.0, f"got {sim:.4f}")

    # Symmetry: sim(a,b) == sim(b,a)
    check("Symmetry", abs(cosine_similarity(v3, v4) - cosine_similarity(v4, v3)) < 1e-12)

    # Known value: [1,1] vs [1,0] → cos(45°) = 1/√2 ≈ 0.7071
    u = {"a": 1.0, "b": 1.0}
    w = {"a": 1.0}
    expected = 1.0 / math.sqrt(2)
    check("Known angle (45°) ≈ 0.7071",
          abs(cosine_similarity(u, w) - expected) < 1e-9,
          f"got {cosine_similarity(u, w):.6f}")


# 6. Query Processing

def test_query_processing():
    section("STEP 6 — Query Processing")

    idf = {"python": 2.0, "machine": 1.5, "learning": 1.0}

    qv = process_query("Python Machine Learning", idf)
    check("Query vector is dict", isinstance(qv, dict))
    check("Query lowercased and matched", "python" in qv, str(qv))
    check("Unknown terms absent", "java" not in qv)

    # Empty query
    qv_empty = process_query("", idf)
    check("Empty query → empty vector", qv_empty == {})

    # Query with only stop words
    qv_stop = process_query("the and is", idf)
    check("Stop-word-only query → empty vector", qv_stop == {})


# 7. Ranking

def test_ranking():
    section("STEP 8 — Ranking")

    query_vector = {"python": 1.0, "learning": 0.5}
    doc_tfidf = {
        "doc_python.txt": {"python": 2.0, "learning": 1.0, "data": 0.5},
        "doc_java.txt":   {"java": 2.0, "oop": 1.5},
        "doc_mixed.txt":  {"python": 0.5, "java": 1.0},
    }
    ranked = rank_documents(query_vector, doc_tfidf)

    check("Returns a list", isinstance(ranked, list))
    check("doc_java.txt absent (score=0)", all(r["doc"] != "doc_java.txt" for r in ranked))
    check("doc_python.txt ranked #1", ranked[0]["doc"] == "doc_python.txt",
          str([r["doc"] for r in ranked]))
    check("Results sorted descending",
          all(ranked[i]["score"] >= ranked[i+1]["score"] for i in range(len(ranked)-1)))
    check("Each result has 'doc' and 'score' keys",
          all("doc" in r and "score" in r for r in ranked))


# 8. Load Documents

def test_load_documents():
    section("STEP 1 — Document Loading")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write sample files
        with open(os.path.join(tmpdir, "a.txt"), "w") as f:
            f.write("Hello world")
        with open(os.path.join(tmpdir, "b.txt"), "w") as f:
            f.write("Python is great")
        # Non-txt file (should be ignored)
        with open(os.path.join(tmpdir, "notes.md"), "w") as f:
            f.write("This should be ignored")

        docs = load_documents(tmpdir)
        check("Loads .txt files", len(docs) == 2, f"found {len(docs)}")
        check("Non-txt ignored", "notes.md" not in docs)
        check("Content intact", "Hello world" in docs.get("a.txt", ""))

    # Non-existent folder
    try:
        load_documents("/nonexistent/path")
        check("Missing folder raises FileNotFoundError", False)
    except FileNotFoundError:
        check("Missing folder raises FileNotFoundError", True)


# 9. Full Integration via SearchEngine

def test_search_engine_integration():
    section("STEP 9 — Full SearchEngine Integration")

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "space.txt"), "w") as f:
            f.write("Astronauts explored the Moon. NASA sent rockets to orbit. "
                    "The space shuttle carried satellites into orbit.")
        with open(os.path.join(tmpdir, "cooking.txt"), "w") as f:
            f.write("Baking requires flour sugar and eggs. "
                    "Boiling pasta needs salted water and heat.")
        with open(os.path.join(tmpdir, "python.txt"), "w") as f:
            f.write("Python programming language is used for machine learning. "
                    "Data scientists write Python scripts for analysis.")

        se = SearchEngine(tmpdir)
        se.build_index()
        check("Index built without error", se._built)

        # Relevant query
        result = se.search("astronauts Moon NASA rockets")
        check("Relevant query returns results", len(result["results"]) > 0)
        check("Top result is space.txt", result["results"][0]["doc"] == "space.txt",
              str([r["doc"] for r in result["results"]]))
        check("Tokens present in result", len(result["tokens"]) > 0)
        check("No error in result", result["error"] is None)

        # Unrelated query returns no match for irrelevant doc
        result2 = se.search("python machine learning data")
        check("Python query matches python.txt", result2["results"][0]["doc"] == "python.txt",
              str([r["doc"] for r in result2["results"]]))

        # Stats
        stats = se.get_index_stats()
        check("Stats has num_documents", stats["num_documents"] == 3)
        check("Stats has vocabulary_size", stats["vocabulary_size"] > 0)


# 10. Edge Cases

def test_edge_cases():
    section("EDGE CASES")

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "doc.txt"), "w") as f:
            f.write("The quick brown fox jumps over the lazy dog.")

        se = SearchEngine(tmpdir)
        se.build_index()

        # Empty query
        r = se.search("")
        check("Empty query returns error msg", r["error"] is not None, r["error"])
        check("Empty query returns [] results", r["results"] == [])

        # Whitespace-only
        r = se.search("   ")
        check("Whitespace query returns error msg", r["error"] is not None)

        # Stop words only
        r = se.search("the and or but")
        check("Stop-words-only query returns error", r["error"] is not None)

        # Term not in corpus
        r = se.search("zzzznotinany corpus termxyz")
        check("Unknown term query: no crash", True)
        check("Unknown term: 0 results", len(r["results"]) == 0)

        # Very long query
        long_q = " ".join(["information"] * 50)
        r = se.search(long_q)
        check("Very long query: no crash", True)

        # Query with only punctuation
        r = se.search("!!!???...,,,")
        check("Punctuation-only query: error returned", r["error"] is not None)


# 11. Real Dataset Smoke Test

def test_real_dataset():
    section("REAL DATASET — Smoke Test")

    dataset_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    if not os.path.isdir(dataset_dir):
        check("Dataset folder exists", False, "Skipped — dataset/ not found")
        return

    se = SearchEngine(dataset_dir)
    se.build_index()
    stats = se.get_index_stats()

    check("Real dataset loaded", stats["num_documents"] > 0,
          f"{stats['num_documents']} docs")
    check("Vocabulary non-trivial", stats["vocabulary_size"] > 50,
          f"{stats['vocabulary_size']} terms")

    r = se.search("machine learning neural network")
    check("ML query: results returned", len(r["results"]) > 0)
    if r["results"]:
        check("ML query: machine_learning.txt is top result",
              "machine_learning" in r["results"][0]["doc"],
              r["results"][0]["doc"])

    r2 = se.search("space Mars Moon astronaut")
    check("Space query: results returned", len(r2["results"]) > 0)
    if r2["results"]:
        check("Space query: space_exploration.txt is top result",
              "space" in r2["results"][0]["doc"],
              r2["results"][0]["doc"])

    r3 = se.search("climate greenhouse carbon emissions")
    check("Climate query: correct doc ranked #1",
          r3["results"] and "climate" in r3["results"][0]["doc"],
          r3["results"][0]["doc"] if r3["results"] else "no results")


# Runner

def run_all():
    print("\n" + "═"*55)
    print("  LEXIS Search Engine — Full Test Suite")
    print("═"*55)

    test_tokenizer()
    test_tf()
    test_idf()
    test_tfidf()
    test_cosine()
    test_query_processing()
    test_ranking()
    test_load_documents()
    test_search_engine_integration()
    test_edge_cases()
    test_real_dataset()

    passed = sum(1 for _, ok, _ in results if ok)
    failed = sum(1 for _, ok, _ in results if not ok)

    print(f"\n{'═'*55}")
    print(f"  Results: {PASS} {passed} passed  |  {FAIL} {failed} failed  |  {len(results)} total")
    print("═"*55 + "\n")

    if failed:
        print("Failed tests:")
        for name, ok, detail in results:
            if not ok:
                print(f"  {FAIL}  {name}  [{detail}]")
        sys.exit(1)
    else:
        print("  All tests passed! 🎉\n")


if __name__ == "__main__":
    run_all()
