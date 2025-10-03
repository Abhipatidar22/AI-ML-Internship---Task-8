import argparse
from pathlib import Path
from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris


def load_dataset(csv_path: Optional[Union[str, Path]], features: Optional[List[str]]) -> pd.DataFrame:
    if csv_path is None:
        iris = load_iris(as_frame=True)
        df = iris.frame.copy()
        # Only numeric features; drop target
        if 'target' in df.columns:
            df = df.drop(columns=['target'])
        return df

    df = pd.read_csv(csv_path)
    if features:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing features in CSV: {missing}")
        df = df[features]
    # keep only numeric
    df = df.select_dtypes(include=[np.number]).dropna()
    if df.shape[1] < 2:
        raise ValueError("Dataset must contain at least two numeric columns after preprocessing.")
    return df


def elbow_method(X: np.ndarray, k_min: int = 2, k_max: int = 10, random_state: int = 42) -> List[float]:
    inertias = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(X)
        inertias.append(km.inertia_)
    return inertias


def best_k_by_knee(inertias: List[float], k_min: int = 2) -> int:
    # Simple knee detection by maximum curvature via second derivative approximation
    ys = np.array(inertias)
    ks = np.arange(k_min, k_min + len(inertias))
    if len(ys) < 3:
        return k_min
    second = np.abs(np.diff(ys, n=2))
    idx = np.argmax(second) + 1  # shift for second derivative position
    return int(ks[idx])


def fit_kmeans(X: np.ndarray, k: int, random_state: int = 42):
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(X)
    return km, labels


def plot_elbow(inertias: List[float], out_file: Optional[Path], k_min: int = 2, show: bool = False):
    ks = list(range(k_min, k_min + len(inertias)))
    plt.figure(figsize=(6,4))
    sns.lineplot(x=ks, y=inertias, marker='o')
    plt.title('Elbow Method (Inertia vs K)')
    plt.xlabel('K')
    plt.ylabel('Inertia (Within-Cluster SSE)')
    plt.xticks(ks)
    plt.tight_layout()
    if out_file is not None:
        plt.savefig(out_file, dpi=150)
    if show:
        plt.show(block=True)
    plt.close()


def plot_clusters_2d(X: np.ndarray, labels: np.ndarray, out_file: Optional[Path], title: str = 'K-Means Clusters (2D via PCA)', show: bool = False):
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)
    plt.figure(figsize=(6,5))
    palette = sns.color_palette('tab10', n_colors=len(np.unique(labels)))
    sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=labels, palette=palette, s=40, edgecolor='k')
    plt.title(title)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    if out_file is not None:
        plt.savefig(out_file, dpi=150)
    if show:
        plt.show(block=True)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='K-Means clustering with elbow method and silhouette evaluation.')
    parser.add_argument('--csv', type=str, default=None, help='Path to CSV dataset. If omitted, uses Iris dataset.')
    parser.add_argument('--features', type=str, nargs='*', help='Optional list of feature column names to keep.')
    parser.add_argument('--standardize', action='store_true', help='Standardize features before clustering.')
    parser.add_argument('--k', type=int, default=None, help='Number of clusters. If omitted, chosen via elbow knee.')
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=10)
    parser.add_argument('--out', type=str, default='.', help='Output directory for plots and results (default: current folder).')
    parser.add_argument('--mall', action='store_true', help='Use Mall Customer Segmentation defaults (tries local data/Mall_Customers.csv or public URLs; features Age, Annual Income (k$), Spending Score (1-100)).')
    parser.add_argument('--show', '--show-plots', dest='show', action='store_true', help='Display plots in windows during execution.')
    parser.add_argument('--no-save', action='store_true', help='Do not save plots/CSV/report to disk.')
    parser.add_argument('--preview', action='store_true', help='Print dataset columns and first rows before running.')
    args = parser.parse_args()

    out_dir = Path(args.out)
    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Convenience preset for Mall Customers dataset
    features = args.features
    csv_arg = args.csv
    if args.mall:
        if not features:
            features = [
                'Age',
                'Annual Income (k$)',
                'Spending Score (1-100)'
            ]
        if csv_arg is None:
            # Prefer local file if available
            local_path = Path('data') / 'Mall_Customers.csv'
            if local_path.exists():
                csv_arg = str(local_path)
            else:
                # Try known public mirrors
                candidate_urls = [
                    'https://raw.githubusercontent.com/amankharwal/Website-data/master/Mall_Customers.csv',
                    'https://raw.githubusercontent.com/insaid2018/Term-2/master/Data/Mall_Customers.csv',
                    'https://raw.githubusercontent.com/Deepika506/Mall-Customers-Segmentation-for-Marketing/master/Mall_Customers.csv'
                ]
                for url in candidate_urls:
                    try:
                        # probe quickly with pandas (will raise on 404)
                        _ = pd.read_csv(url, nrows=5)
                        csv_arg = url
                        break
                    except Exception:
                        continue
                if csv_arg is None:
                    raise FileNotFoundError(
                        'Mall dataset not found. Please place Mall_Customers.csv in the ./data folder '
                        'or pass --csv <path>.')

    # Allow URL strings or local paths
    if csv_arg and (str(csv_arg).startswith('http://') or str(csv_arg).startswith('https://')):
        csv_path = csv_arg
    else:
        csv_path = Path(csv_arg) if csv_arg else None
        if isinstance(csv_path, Path) and csv_path is not None and csv_arg is not None and not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found at {csv_path}. Place the file there or pass a valid --csv path.")
    df = load_dataset(csv_path, features)

    if args.preview:
        print("Columns:", list(df.columns))
        print("Shape:", df.shape)
        print("Head:\n", df.head())

    scaler = StandardScaler() if args.standardize else None
    X = df.values
    if scaler:
        X = scaler.fit_transform(X)

    inertias = elbow_method(X, k_min=args.k_min, k_max=args.k_max)
    elbow_path = (out_dir / 'elbow_plot.png') if not args.no_save else None
    plot_elbow(inertias, elbow_path, k_min=args.k_min, show=args.show)

    if args.k is None:
        k = best_k_by_knee(inertias, k_min=args.k_min)
    else:
        k = args.k

    km, labels = fit_kmeans(X, k)
    sil = silhouette_score(X, labels)

    cluster_path = (out_dir / 'cluster_plot.png') if not args.no_save else None
    plot_clusters_2d(X, labels, cluster_path, show=args.show)

    if not args.no_save:
        out_df = df.copy()
        out_df['cluster'] = labels
        out_df.to_csv(out_dir / 'clustered_data.csv', index=False)

    report = (
        f"Rows: {df.shape[0]}\n"
        f"Features: {df.shape[1]}\n"
        f"Chosen K: {k}\n"
        f"Inertias: {inertias}\n"
        f"Silhouette Score: {sil:.4f}\n"
    )
    if not args.no_save:
        (out_dir / 'report.txt').write_text(report, encoding='utf-8')

    print('Done!')
    print(report)
    if not args.no_save:
        print(f"Artifacts saved to: {out_dir.resolve()}")


if __name__ == '__main__':
    main()
