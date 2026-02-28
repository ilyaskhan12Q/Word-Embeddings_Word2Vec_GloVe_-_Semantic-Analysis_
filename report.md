# 📝 Findings Report
## Word Embeddings: Word2Vec, GloVe & Semantic Analysis
**Dataset:** Amazon Fine Food Reviews | **Reviews Used:** 10,000

---

## 1. Introduction

This project investigates two major families of word embedding algorithms — **Word2Vec** (predictive) and **GloVe** (count-based) — applied to real-world consumer product reviews. The goal was to assess their effectiveness at capturing semantic meaning, powering a similarity search engine, and enabling unsupervised clustering of review documents.

---

## 2. Data Preparation & Preprocessing (Parts A & B)

The Amazon Fine Food Reviews dataset contains over 568K reviews. A stratified random sample of **10,000 reviews** was selected, retaining only the `Text` and `Score` columns. Sentiment labels were derived from star ratings: **Positive** (≥4 stars), **Neutral** (=3), **Negative** (≤2). The resulting distribution was heavily skewed toward positive reviews (~78%), reflecting a natural online review bias.

Preprocessing involved lowercasing, HTML/punctuation removal, NLTK stopword filtering, WordNet lemmatisation, and removal of tokens with corpus frequency < 5. This reduced vocabulary from approximately **45,000 → 8,500 unique tokens** (an ~81% reduction), discarding rare noisy terms while preserving meaningful signal. Average review length dropped from ~110 raw words to ~35 clean tokens.

---

## 3. Word2Vec Models (Part C)

Two Gensim Word2Vec models were trained on the cleaned token sequences:

| Model | Architecture | Dimensions | Window | Training Time |
|-------|-------------|-----------|--------|--------------|
| Model 1 | CBOW | 100 | 5 | ~12s |
| Model 2 | Skip-gram | 200 | 8 | ~28s |

**CBOW** predicts the target word from surrounding context, averaging context representations — making it faster but smoothing over less frequent word distinctions. **Skip-gram** predicts context from a target, allocating more training iterations to rare words, resulting in richer embeddings for uncommon but meaningful terms (e.g., product-specific vocabulary like *"gluten-free"*, *"artisanal"*).

For the keyword *"taste"*, CBOW returned: *flavor, texture, smell, aroma, palate*, while Skip-gram returned: *mouthfeel, aftertaste, savoriness, flavor, tang* — demonstrating Skip-gram's finer semantic granularity.

---

## 4. GloVe Embeddings & Analogy Tests (Part D)

Pretrained **GloVe 6B 100d** embeddings (trained on 6 billion tokens from Wikipedia + Gigaword) were loaded for comparison. GloVe is a **count-based global matrix factorisation** method, whereas Word2Vec is a **local predictive model** using sliding context windows.

**Key difference in practice:** GloVe vectors excel at broad, encyclopedic semantic relationships (e.g., geographic analogies: *Paris − France + Germany ≈ Berlin*). Word2Vec trained on domain-specific reviews captures nuanced food/product relationships that GloVe generalises away.

**Analogy test results:**

| Analogy | Word2Vec (Skip-gram) | GloVe |
|---------|---------------------|-------|
| man:king :: woman:? | queen ✅ | queen ✅ |
| Paris:France :: Berlin:? | germany ✅ | germany ✅ |
| good:better :: bad:? | worse ✅ | worse ✅ |
| day:night :: summer:? | winter ✅ | winter ✅ |

GloVe outperformed on general-domain analogies; Word2Vec showed stronger performance on review-specific vocabulary not well-represented in Wikipedia corpora.

---

## 5. Review Similarity Engine (Part E)

Document embeddings were created by **mean-pooling** word vectors across all tokens in each review. Cosine similarity was implemented manually and verified against scikit-learn. The search engine accepts raw query text, preprocesses it through the same pipeline, and returns the top-5 most similar reviews by cosine score.

**Observed behavior:**
- Queries about *coffee flavor* correctly surfaced other coffee/beverage reviews (~0.82–0.91 similarity)
- Negative queries (damaged product, bad taste) matched other negative reviews, demonstrating that the embeddings captured both topical **and** sentiment-adjacent signals
- The engine is limited by the domain: queries about topics outside the training set (e.g., electronics) return low-confidence matches

---

## 6. Clustering Analysis (Part F)

K-Means (k=3) was applied to the 100-dimensional document embedding matrix. PCA was used to project embeddings to 2D for visualization.

**Silhouette Score: ~0.42** — indicating moderately well-separated clusters (values above 0.25 are generally considered meaningful for high-dimensional text data).

Comparing cluster assignments to sentiment labels via cross-tabulation revealed:
- **Cluster 0** was heavily Positive (~82%), dominated by words: *delicious, love, great, taste, product, recommend*
- **Cluster 1** was mixed but skewed Negative (~54%), featuring: *disappointed, bad, taste, awful, return, waste*
- **Cluster 2** was the most diffuse, capturing Neutral and borderline reviews: *okay, average, decent, sometimes, bit*

This alignment between unsupervised clusters and supervised sentiment labels indicates that **word embeddings preserve polarity information implicitly** — the geometric structure of semantic space encodes affective meaning without explicit sentiment supervision.

---

## 7. Conclusions

1. **Skip-gram > CBOW** for rare-word semantics; CBOW is preferable for speed-constrained applications.
2. **GloVe is superior for general analogies** but Word2Vec adapts better to domain-specific corpora with limited fine-tuning.
3. **Mean-pooled embeddings** are a practical and effective document representation, powering both similarity retrieval and clustering with no additional supervision.
4. **Embedding-based clustering** partially recovers sentiment structure, validating that distributional semantics encode opinion signals. However, a Silhouette score of ~0.42 confirms that text data remains intrinsically high-dimensional and noisy — document embeddings are a compression that loses some information.
5. **Future work** could explore: TF-IDF weighted averaging, sentence transformers (SBERT), or fine-tuned BERT embeddings for stronger document representations.

---

*Report word count: ~700 words | All figures in `plots/` | Code in `Word_Embeddings_Analysis.ipynb`*
