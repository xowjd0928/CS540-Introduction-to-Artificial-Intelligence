from scipy.linalg import eigh
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

def load_data(filepath):
    data = []
    # Open the file and use csv.DictReader to read it
    with open(filepath, 'r', newline='') as file:
        reader = csv.DictReader(file)
        # Convert OrderedDicts to regular dictionaries if necessary
        for row in reader:
            data.append(dict(row))
    return data
def calc_features(row):
    # Extract and convert the relevant stats to float, ensuring proper conversion
    x1 = float(row['Population'])
    x2 = float(row['Net migration'])
    x3 = float(row['GDP ($ per capita)'])
    x4 = float(row['Literacy (%)'])
    x5 = float(row['Phones (per 1000)'])
    x6 = float(row['Infant mortality (per 1000 births)'])
    
    # Return a NumPy array of shape (6,) and dtype float64
    return np.array([x1, x2, x3, x4, x5, x6], dtype=np.float64)

def hac(features):
    n = len(features)  # Number of initial data points (clusters)
    
    # Initialize an (n-1) x 4 array to store the clustering process
    Z = np.zeros((n - 1, 4))
    
    # Initialize the distance matrix, containing distances between all feature vectors
    distance_matrix = np.zeros((n, n))
    
    # Calculate the initial distance matrix (Euclidean distances between all points)
    for i in range(n):
        for j in range(i + 1, n):
            distance_matrix[i, j] = distance_matrix[j, i] = np.linalg.norm(features[i] - features[j])

    # Track the current cluster size for each data point (initially, each cluster is of size 1)
    cluster_sizes = np.ones(n)
    
    # Keep track of active clusters' indices (initially, each data point is its own cluster)
    active_clusters = list(range(n))

    for m in range(n - 1):  # Perform (n-1) merges
        # Find the closest pair of clusters
        min_distance = float('inf')
        cluster_1, cluster_2 = None, None

        # Iterate over active clusters and find the closest pair
        for i in range(len(active_clusters)):
            for j in range(i + 1, len(active_clusters)):
                idx1 = active_clusters[i]
                idx2 = active_clusters[j]
                distance = distance_matrix[idx1, idx2]
                
                # Apply tie-breaking rules for equal distances
                if distance < min_distance or (distance == min_distance and (idx1 < cluster_1 or (idx1 == cluster_1 and idx2 < cluster_2))):
                    min_distance = distance
                    cluster_1, cluster_2 = idx1, idx2

        # Record the merge in Z
        Z[m, 0] = min(cluster_1, cluster_2)  # Store the smaller index first
        Z[m, 1] = max(cluster_1, cluster_2)  # Store the larger index second
        Z[m, 2] = min_distance  # Store the distance between the two clusters
        Z[m, 3] = cluster_sizes[cluster_1] + cluster_sizes[cluster_2]  # Store the size of the new cluster

        # Update cluster sizes for the newly formed cluster
        new_cluster_size = Z[m, 3]
        
        # Add a new row and column to the distance matrix for the new cluster
        # The new distance matrix will have size (n + m + 1) x (n + m + 1)
        new_distance_matrix = np.zeros((n + m + 1, n + m + 1))
        
        # Copy the old distance matrix into the new one
        new_distance_matrix[:n + m, :n + m] = distance_matrix[:n + m, :n + m]
        
        # Update distances between the new cluster and existing clusters
        new_cluster_idx = n + m  # New cluster index is (n + merge step number)
        for idx in active_clusters:
            if idx != cluster_1 and idx != cluster_2:
                # Single-linkage: Minimum distance between the new cluster and all other clusters
                distance_to_new_cluster = min(distance_matrix[cluster_1, idx], distance_matrix[cluster_2, idx])
                new_distance_matrix[new_cluster_idx, idx] = new_distance_matrix[idx, new_cluster_idx] = distance_to_new_cluster

        # Update the distance matrix
        distance_matrix = new_distance_matrix

        # Remove merged clusters (cluster_1 and cluster_2) from active_clusters and add the new one
        active_clusters.remove(cluster_1)
        active_clusters.remove(cluster_2)
        active_clusters.append(new_cluster_idx)

        # Update cluster sizes array
        cluster_sizes = np.append(cluster_sizes, new_cluster_size)

    return Z


def fig_hac(Z, names):
    # Initialize a figure
    fig = plt.figure(figsize=(10, 6))
    
    # Create the dendrogram with the provided linkage matrix Z and country names as labels
    dendrogram(Z, labels=names, leaf_rotation=90)
    
    # Use tight layout to prevent labels from being cut off
    plt.tight_layout()
    
    # Return the figure for further use or display
    return fig
def normalize_features(features):
    # Convert list of feature vectors into a NumPy array for easier column-wise operations
    features_array = np.array(features)

    # Calculate the min and max for each feature (column)
    col_min = np.min(features_array, axis=0)
    col_max = np.max(features_array, axis=0)

    # Normalize the features using the formula: (x - min) / (max - min)
    normalized_features = (features_array - col_min) / (col_max - col_min)

    # Convert back to list of NumPy arrays
    return [np.array(f, dtype=np.float64) for f in normalized_features]