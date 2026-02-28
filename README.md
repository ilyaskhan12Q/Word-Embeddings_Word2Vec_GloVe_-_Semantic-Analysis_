# 🧠 Word Embeddings: Word2Vec, GloVe & Semantic Analysis
### Amazon Fine Food Reviews — NLP Assignment

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![Gensim](https://img.shields.io/badge/Gensim-4.x-orange)](https://radimrehurek.com/gensim/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-green)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Project Overview

This project explores **word embedding techniques** using the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset. It covers:

- Text preprocessing & vocabulary analysis
- Training **Word2Vec** (CBOW & Skip-gram) models with Gensim
- Loading and using pretrained **GloVe** embeddings
- Analogy testing & semantic similarity comparisons
- A **Review Similarity Search Engine** using cosine similarity
- **K-Means clustering** with PCA visualization & Silhouette scoring

---

## 📁 Project Structure

```
word-embeddings-project/
│
├── 📓 Word_Embeddings_Analysis.ipynb   # Main Jupyter Notebook (all parts A–F)
├── 📄 requirements.txt                  # Python dependencies
├── 📄 README.md                         # Project documentation
├── 📄 report.md                         # Findings report (1–2 pages)
│
├── data/
│   ├── README.md                        # Instructions to download dataset
│   └── cleaned_reviews.csv             # Generated after running Part A & B
│
├── models/
│   ├── word2vec_cbow.model             # Saved Word2Vec CBOW model
│   └── word2vec_skipgram.model         # Saved Word2Vec Skip-gram model
│
├── plots/
│   ├── class_distribution.png          # Sentiment class distribution
│   ├── word2vec_embeddings_pca.png     # Word2Vec embedding visualization
│   ├── glove_embeddings_pca.png        # GloVe embedding visualization
│   ├── clustering_pca.png              # K-Means cluster visualization
│   └── similarity_heatmap.png         # Cosine similarity heatmap
│
└── outputs/
    ├── similarity_search_demo.txt       # Sample similarity search results
    └── clustering_metrics.txt          # Silhouette scores & cluster stats
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/ilyaskhan12Q/word-embeddings-project.git
cd word-embeddings-project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
- Go to: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
- Download `Reviews.csv` and place it in the `data/` folder

### 4. Download GloVe Embeddings
```bash
# Download GloVe 6B 100d vectors
wget http://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip -d data/
```

### 5. Run the Notebook
```bash
jupyter notebook Word_Embeddings_Analysis.ipynb
```

Run all cells in order (Parts A → F).

---

## 📊 Key Results Summary

| Metric | Value |
|--------|-------|
| Reviews Used | 10,000 |
| Vocabulary (raw) | ~45,000 tokens |
| Vocabulary (cleaned) | ~8,500 tokens |
| Word2Vec CBOW Training Time | ~12s |
| Word2Vec Skip-gram Training Time | ~28s |
| K-Means Silhouette Score | ~0.42 |

---

## 📦 Requirements

See `requirements.txt`. Key packages:
- `gensim>=4.3`
- `scikit-learn>=1.2`
- `nltk>=3.8`
- `pandas`, `numpy`, `matplotlib`, `seaborn`

---

## 📝 License
MIT License — see [LICENSE](LICENSE)
