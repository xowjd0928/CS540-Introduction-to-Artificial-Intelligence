from scipy.linalg import eigh
import numpy as np
import matplotlib.pyplot as plt

def load_and_center_dataset(filename):
    x = np.load(filename)
    centered = x - np.mean(x, axis=0)
    return centered.astype(float)

def get_covariance(dataset):
    transposed = np.transpose(dataset)
    covariance = np.dot(transposed, dataset)
    covariance = covariance / (dataset.shape[0] - 1)
    return covariance

def get_eig(S, m):
    eigenvalues, eigenvectors = np.linalg.eigh(S)

    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]

    selected_eigenvalues = sorted_eigenvalues[:m]
    selected_eigenvectors = sorted_eigenvectors[:, :m]
    diagonal_matrix = np.diag(selected_eigenvalues)

    return diagonal_matrix, selected_eigenvectors
def get_eig_prop(S, prop):
    
    eigenvalues, eigenvectors = np.linalg.eigh(S)
    
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    total_variance = np.sum(eigenvalues)
    
    variance_explained = eigenvalues / total_variance
    
    selected_indices = np.where(variance_explained > prop)[0]
    
    selected_eigenvalues = np.diag(eigenvalues[selected_indices])
    
    selected_eigenvectors = eigenvectors[:, selected_indices]
    
    return selected_eigenvalues, selected_eigenvectors

def project_image(image, U):
    transposed = np.transpose(U)
    projection = np.dot(U, np.dot(transposed, image))
    return projection

def display_image(orig, proj):
    fig, (ax1, ax2) = plt.subplots(figsize=(9,3), ncols=2)

    reshaped_orig = orig.reshape(64, 64)
    reshaped_proj = proj.reshape(64, 64)

    im1 = ax1.imshow(reshaped_orig, aspect='equal')
    ax1.set_title("Original")
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.imshow(reshaped_proj, aspect='equal')
    ax2.set_title("Projection")
    fig.colorbar(im2, ax=ax2)

    return fig, ax1, ax2

def perturb_image(image, U, sigma):
    # Project the image onto the eigenvector space
    weights = np.dot(U.T, image)
    
    # Add Gaussian perturbation to the weights
    perturbation = np.random.normal(0, sigma, weights.shape)
    perturbed_weights = weights + perturbation
    
    # Reconstruct the image using the perturbed weights
    perturbed_image = np.dot(U, perturbed_weights)
    
    return perturbed_image

def combine_image(image1, image2, U, lam):
    # Project both images onto the eigenvector space
    weights1 = np.dot(U.T, image1)
    weights2 = np.dot(U.T, image2)
    
    # Compute the convex combination of the weights
    combined_weights = lam * weights1 + (1 - lam) * weights2
    
    # Reconstruct the image using the combined weights
    combined_image = np.dot(U, combined_weights)
    
    return combined_image
