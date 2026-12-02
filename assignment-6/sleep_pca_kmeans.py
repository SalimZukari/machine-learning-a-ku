import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# --- Load the datasets ---
# Make sure the CSV files are in the same directory as this script
try:
    X_train = pd.read_csv('X_train.csv', header=None)
    y_train = pd.read_csv('y_train.csv', header=None).squeeze('columns')
    X_test = pd.read_csv('X_test.csv', header=None)
    y_test = pd.read_csv('y_test.csv', header=None).squeeze('columns')
except FileNotFoundError as e:
    print(f"Error: {e}. Please ensure the data files are in the correct directory.")
    exit()

# --- 2.1 Principal Component Analysis ---
print("--- Starting PCA Analysis (Question 2.1) ---")
# Standardize the training data before PCA for optimal performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Perform PCA
pca = PCA()
X_train_pca = pca.fit_transform(X_train_scaled)

# Eigenspectrum Plot
plt.figure(figsize=(10, 6))
plt.plot(np.arange(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_, 'o-', linewidth=2, color='blue')
plt.title('Eigenspectrum of the Training Data')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.grid(True)
plt.savefig('eigenspectrum.png')
print("Eigenspectrum plot saved as eigenspectrum.png")


# Calculate components for 90% variance
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
# Find the first index where cumulative variance exceeds 0.90
n_components_90 = np.where(cumulative_variance >= 0.90)[0][0] + 1
print(f"Number of components necessary to explain 90% of the variance: {n_components_90}")

# Scatter plot of the data projected on the first two principal components
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis', alpha=0.7)
plt.title('Training Data Projected on the First Two Principal Components')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(handles=scatter.legend_elements()[0], labels=np.unique(y_train).tolist(), title="Classes")
plt.grid(True)
plt.savefig('pca_scatter.png')
print("PCA scatter plot saved as pca_scatter.png")
print("--- PCA Analysis Finished ---")


# --- 2.2 Clustering using k-means ---
print("\n--- Starting k-means Clustering (Question 2.2) ---")
# Standardize the test data using the scaler fitted on the training data
X_test_scaled = scaler.transform(X_test)

# Perform 5-means clustering with random initialization.
# n_init=10 runs the algorithm 10 times with different random seeds
# and returns the best result.
kmeans_random = KMeans(n_clusters=5, init='random', n_init=10, random_state=42)
kmeans_random.fit(X_test_scaled)

# Project cluster centers onto the PCA space from the training data
cluster_centers_random_pca = pca.transform(kmeans_random.cluster_centers_)

# Visualize the clusters and centers
plt.figure(figsize=(12, 10))
# Plot projected training data for context
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis', alpha=0.4, label='_nolegend_')
# Plot projected cluster centers
plt.scatter(cluster_centers_random_pca[:, 0], cluster_centers_random_pca[:, 1],
            s=300, marker='X', c='red', edgecolor='black', label='k-means Centers', zorder=10)
plt.title('Projected Data with k-means Cluster Centers')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.grid(True)
plt.savefig('kmeans_clusters.png')
print("k-means clustering plot saved as kmeans_clusters.png")
print("--- k-means Clustering Finished ---")

# --- 2.3 Clustering using k-means++ ---
print("\n--- Starting k-means++ Clustering (Question 2.3) ---")
# Perform 5-means++ clustering
kmeans_plus = KMeans(n_clusters=5, init='k-means++', n_init=10, random_state=42)
kmeans_plus.fit(X_test_scaled)

# Project cluster centers to the first two principal components
cluster_centers_plus_pca = pca.transform(kmeans_plus.cluster_centers_)

# Visualize the clusters and centers
plt.figure(figsize=(12, 10))
# Plot projected training data for context
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis', alpha=0.4, label='_nolegend_')
# Plot projected cluster centers
plt.scatter(cluster_centers_plus_pca[:, 0], cluster_centers_plus_pca[:, 1],
            s=300, marker='X', c='red', edgecolor='black', label='k-means++ Centers', zorder=10)
plt.title('Projected Data with k-means++ Cluster Centers')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.grid(True)
plt.savefig('kmeans_plus_clusters.png')
print("k-means++ clustering plot saved as kmeans_plus_clusters.png")
print("--- k-means++ Clustering Finished ---")