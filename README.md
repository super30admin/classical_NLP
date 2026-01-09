# Week 8 — Day 5: Classical NLP Methods

## Goal
Learn the core pre-deep-learning NLP toolkit you still need at FAANG:
- bag-of-words (BoW)
- TF-IDF
- n-grams
- cosine similarity retrieval
- Naive Bayes + Logistic Regression baselines

## Outcome
By the end you will be able to:
- Build a BoW and TF-IDF vectorizer (toy but correct)
- Explain why IDF helps and when it hurts
- Use n-grams to capture local word order
- Implement cosine similarity search over TF-IDF vectors
- Train and evaluate a strong baseline classifier

## How to Start
Open:
- `nlpclassic_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- No hardcoding outputs.
- Offline-only.
- Deterministic behavior.

## Out of Scope
- Neural sequence models / Transformers (later weeks)
- Full production tokenizers (covered in Day 4)

## Notebook Rules
- Must run top-to-bottom.
- Do not rename notebooks.

## Dataset + Why
We use a small built-in labeled corpus (sentiment-ish) so the lab:
- runs offline
- focuses on methodology, not data plumbing

---

## Sections / Tasks

### 0 — Data + Evaluation
- Create a deterministic train/val split
- Implement accuracy + confusion matrix

### 1 — Bag-of-Words (Unigrams)
- Implement:
  - `build_vocab(texts, min_df)`
  - `vectorize_counts(texts, vocab)`
- Compare to a majority-class baseline

### 2 — TF-IDF
- Implement:
  - document frequency (DF)
  - IDF smoothing
  - TF-IDF normalization
- Explain why L2 normalization changes cosine similarity

### 3 — Cosine Similarity Retrieval
- Implement `top_k_similar(query, X_tfidf, texts)`
- Verify behavior on synonyms vs exact matches

### 4 — Classical Models
- Train and compare:
  - Multinomial Naive Bayes (from scratch)
  - Logistic Regression (simple batch GD)

### 5 — N-grams
- Add bigrams and compare performance

---

## Checkpoint Questions
1. Why does Naive Bayes work surprisingly well on BoW features?
2. When might TF-IDF be worse than raw counts?
3. Why do n-grams help? When do they explode feature space?
4. How does cosine similarity differ from dot product and why does normalization matter?

## Interview Angles / Gotchas
- Tokenization and preprocessing choices can dominate results.
- Leakage: do not fit vocabulary/IDF on validation/test.
- Sparse computation: avoid O(V) per example when V is large.

## Submission Expectations
- Completed notebook
- Short answers to checkpoint questions

## Stretch Problems
- Add character n-grams and compare.
- Implement BM25 scoring for retrieval.
- Add a simple calibration check for predicted probabilities.
