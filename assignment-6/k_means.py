import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import pandas as pd # Import the pandas library

# --- Corrected Data Loading ---
# Use pandas to read the CSV, specifying the comma as the decimal separator.
# .values converts the pandas DataFrame to a NumPy array for scikit-learn.
data = pd.read_csv('big-dataset.txt', header=None, decimal=',').values

# --- Part a: Specific Initialization ---
initial_centers_a = np.array([[0, 4], [1, 5], [-1, 5.5]])
kmeans_a = KMeans(n_clusters=3, init=initial_centers_a, n_init=1, random_state=42)
kmeans_a.fit(data)
print(f"Part a - Final Centers:\n{kmeans_a.cluster_centers_}")
print(f"Part a - Cost (Inertia): {kmeans_a.inertia_:.2f}\n")

plt.figure(figsize=(8, 6))
plt.scatter(data[:, 0], data[:, 1], c=kmeans_a.labels_, cmap='viridis')
plt.scatter(kmeans_a.cluster_centers_[:, 0], kmeans_a.cluster_centers_[:, 1], s=200, c='red', marker='X')
plt.title('Part a: Clustering with Poor Initial Centers')
plt.savefig('q3a_specific_init.png')
plt.close()

# --- Part b & c: Multiple Runs ---
def run_kmeans_multiple_times(data, n_runs, init_method):
    costs = []
    center_list = []
    for _ in range(n_runs):
        model = KMeans(n_clusters=3, init=init_method, n_init=1)
        model.fit(data)
        costs.append(model.inertia_)
        # Sort centers to compare them regardless of label order
        centers = np.sort(model.cluster_centers_, axis=0)
        center_list.append(centers)

    best_cost = min(costs)
    best_cost_indices = [i for i, cost in enumerate(costs) if np.isclose(cost, best_cost)]

    best_centers = center_list[best_cost_indices[0]]
    frequency = len(best_cost_indices)

    return best_cost, best_centers, frequency

# --- Part b: Random Initialization ---
best_cost_b, best_centers_b, freq_b = run_kmeans_multiple_times(data, 40, 'random')
print(f"Part b - Best Cost: {best_cost_b:.2f}")
print(f"Part b - Best Centers:\n{best_centers_b}")
print(f"Part b - Frequency of Best: {freq_b} out of 40\n")

# Visualize best clustering for Part b
# Find a good seed by running it a few times or use the one that gave the best result
kmeans_b_best = KMeans(n_clusters=3, init='random', n_init=10, random_state=3) 
kmeans_b_best.fit(data)
plt.figure(figsize=(8, 6))
plt.scatter(data[:, 0], data[:, 1], c=kmeans_b_best.labels_, cmap='viridis')
plt.scatter(kmeans_b_best.cluster_centers_[:, 0], kmeans_b_best.cluster_centers_[:, 1], s=200, c='red', marker='X')
plt.title('Part b: Best Clustering with Random Initialization')
plt.savefig('q3b_random_init.png')
plt.close()

# --- Part c: k-means++ Initialization ---
best_cost_c, best_centers_c, freq_c = run_kmeans_multiple_times(data, 40, 'k-means++')
print(f"Part c - Best Cost: {best_cost_c:.2f}")
print(f"Part c - Best Centers:\n{best_centers_c}")
print(f"Part c - Frequency of Best: {freq_c} out of 40\n")