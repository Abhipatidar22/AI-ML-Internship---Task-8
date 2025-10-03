# Task 8: Clustering with K-Means

This mini-project performs unsupervised learning with K-Means clustering.

Features:
- Load a dataset from CSV (or auto-load Iris if no CSV provided)
- Optional feature selection and standardization
- Elbow method (inertia vs K) to estimate optimal clusters
- Fit K-Means and visualize clusters (2D via PCA if needed)
- Evaluate with Silhouette Score

## Quick start

1. Create a Python environment and install dependencies:

```powershell
# From this folder
python -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

2. Run with the default Iris dataset:

```powershell
python src\kmeans_clustering.py --out outputs
```

3. Run with your own CSV (must contain only numeric feature columns or use --features):

```powershell
python src\kmeans_clustering.py --csv data\your_dataset.csv --features col1 col2 col3 --out outputs
```

Optional flags: see `python src\kmeans_clustering.py -h`.

Artifacts are saved in `outputs/`:
- `elbow_plot.png`
- `cluster_plot.png`
- `clustered_data.csv`
- `report.txt`
