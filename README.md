# Embedding Space Explorer

Interactive visualization of document embeddings using the Enron email corpus. Built to demonstrate how neural networks understand semantic similarity in document retrieval systems.

## Live Demo

[View the live demo](https://karanpraharaj.com/enron-embedding-explorer)

## Features

- **Interactive 2D visualization** of document embeddings projected via UMAP
- **Hover tooltips** showing email previews
- **Click to expand** full email content and nearest neighbors
- **Semantic search** to find similar documents
- **Model comparison** between generic and domain-fine-tuned embeddings
- **Color coding** by department, topic, or sender

## Tech Stack

- D3.js for visualization
- sentence-transformers for embeddings (`all-MiniLM-L6-v2`)
- UMAP for dimensionality reduction
- Vanilla JavaScript (no framework dependencies)

## Local Development

```bash
# Serve locally
python -m http.server 8000

# Open http://localhost:8000
```

## Generating Your Own Embeddings

```bash
# Install dependencies
pip install sentence-transformers umap-learn numpy

# Generate embeddings from Enron corpus
python scripts/generate_embeddings.py --corpus /path/to/enron --output data/embeddings.json

# Or use sample data
python scripts/generate_embeddings.py --use-sample --output data/embeddings.json
```

## Data Source

The [Enron Email Dataset](https://www.cs.cmu.edu/~enron/) contains approximately 500,000 emails from 150 users, released as part of the FERC investigation. This visualization uses a curated sample to demonstrate embedding behavior.

## Why This Matters

In retrieval-augmented generation (RAG) systems, embedding quality determines what documents get retrieved. Understanding how embeddings cluster—and where they fail—is essential for building reliable document search in high-stakes domains like legal e-discovery.
