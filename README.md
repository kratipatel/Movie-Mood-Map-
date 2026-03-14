# 🎬 Movie Mood Map — Movie Emotion Classifier & Interactive Gradient Map

> Fine-tuned a transformer model to classify movie moods from plot descriptions, then visualized 1,000+ films as an interactive color-gradient tile map with real-time recommendations.

---

##  Project Overview

Movie Mood Map is an end-to-end NLP + visualization project that:

1. **Fine-tunes DistilBERT** on a labeled emotion dataset to classify text into emotional categories
2. **Maps emotions → cinematic moods** (e.g. fear → Tense, joy → Uplifting)
3. **Generates semantic embeddings** using Sentence Transformers to capture plot similarity
4. **Reduces 384 dimensions → 2D** using UMAP so similar movies cluster together
5. **Renders a gradient tile map** where color zones flow smoothly across the grid
6. **Recommends similar movies** on hover using cosine similarity between embeddings

---

## ML Pipeline

```
Raw Movie Overviews
        │
        ▼
 DistilBERT Fine-Tuned       ← trained on dair-ai/emotion (16k examples)
 Emotion Classifier
        │
        ▼
  Mood Labels                ← joy→Uplifting, fear→Tense, love→Romantic, etc.
        │
        ▼
 Sentence Transformers       ← all-MiniLM-L6-v2, 384-dim embeddings
        │
        ▼
      UMAP                   ← 384D → 2D, cosine metric
        │
        ▼
  Gradient Tile Map          ← Gaussian-blurred color grid (Plotly + custom JS)
        │
        ▼
  Hover Recommender          ← cosine similarity on embeddings, top-3 per tile
```

---

##  Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| ML / NLP | HuggingFace Transformers, DistilBERT, Sentence Transformers |
| Dataset | [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (~16k labeled sentences) |
| Dimensionality Reduction | UMAP |
| Visualization | Plotly, custom HTML/CSS/JavaScript |
| Data Processing | Pandas, NumPy, Scikit-learn, SciPy |
| Environment | Google Colab (T4 GPU) |

---

##  Model Performance

| Emotion | F1 Score |
|---|---|
| Sadness | 0.97 |
| Joy | 0.94 |
| Anger | 0.93 |
| Fear | 0.88 |
| Love | 0.83 |
| Surprise | 0.78 |
| **Weighted Avg** | **~0.92** |

Trained for 3 epochs on T4 GPU. Accuracy per epoch: 93.5% → 93.2% → 93.8%.

---

##  Mood Color Mapping

| Emotion (model) | Movie Mood | Color |
|---|---|---|
| joy | Uplifting | 🟡 Gold |
| sadness | Melancholic | 🔵 Steel Blue |
| love | Romantic | 🩷 Pink |
| anger | Intense | 🔴 Crimson |
| fear | Tense | 🟣 Purple |
| surprise | Thrilling | 🟠 Orange |

---



##  Repository Structure

```
cinemood/
├── cinemood.ipynb          # Main Colab notebook (all steps)
├── imdb_top_1000.csv       # Dataset (IMDB Top 1000 movies)
├── movie_mood_map.html     # Final interactive visualization (export)
├── requirements.txt        # Python dependencies
└── README.md
```



---

##  Key Concepts Demonstrated

- **Transfer Learning** — fine-tuning a pre-trained transformer (DistilBERT) on a downstream classification task
- **NLP / Text Classification** — sequence classification on movie plot descriptions
- **Feature Extraction** — sentence-level semantic embeddings with MiniLM
- **Dimensionality Reduction** — UMAP with cosine distance metric
- **Content-Based Filtering** — movie recommendations via cosine similarity on embeddings
- **Data Visualization** — Gaussian-blurred color grids, interactive HTML export with custom JS tooltips

---

##  Dataset

**IMDB Top 1000 Movies** — publicly available on [Kaggle](https://www.kaggle.com/datasets/harshitshankhdhar/imdb-dataset-of-top-1000-movies-and-tv-shows)

Fields used: `Series_Title`, `Overview`, `IMDB_Rating`, `Meta_score`, `Genre`, `Director`, `Poster_Link`, `Released_Year`

---



---

