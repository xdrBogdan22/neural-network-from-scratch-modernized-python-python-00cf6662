#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def visualize_network(network, dataset, learning_rate, n_epoch):
    """Visualize network structure and decision boundaries"""
    # Train the network
    print("Training network for visualization...")
    network.train(dataset, learning_rate, n_epoch)
    
    # Print network structure
    network.print_network()
    
    # Make predictions on training data
    print("\nPredictions:")
    for row in dataset:
        prediction = network.predict(row[:-1])
        print(f"Expected={int(row[-1])}, Predicted={prediction}")
    
    # If matplotlib is available, visualize decision boundaries
    try:
        plot_decision_boundary(network, dataset)
    except Exception as e:
        print(f"\nCould not create visualization: {e}")
        print("Install matplotlib for visualization capabilities.")

def plot_decision_boundary(network, dataset):
    """Plot decision boundary for a 2D dataset"""
    # Extract features and labels
    X = np.array([row[:-1] for row in dataset])
    y = np.array([row[-1] for row in dataset])
    
    # Check if dataset is 2D (for visualization)
    if X.shape[1] != 2:
        print("\nNote: Decision boundary visualization only available for 2D data.")
        return
    
    # Create mesh grid
    h = 0.02  # Step size in the mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # Make predictions on mesh grid points
    Z = np.array([network.predict([x, y]) for x, y in zip(xx.ravel(), yy.ravel())])
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF']))
    
    # Plot training points
    colors = ['red', 'green', 'blue']
    for i, color in enumerate(colors):
        idx = np.where(y == i)
        plt.scatter(X[idx, 0], X[idx, 1], c=color, label=f'Class {i}', edgecolors='k')
    
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title('Neural Network Decision Boundary')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    
    # Save the plot
    plt.savefig('decision_boundary.png')
    print("\nDecision boundary visualization saved as 'decision_boundary.png'")