#!/usr/bin/env python3

import argparse
import numpy as np
from data_processor import DataProcessor
from neural_network import NeuralNetwork
from model_evaluation import evaluate_algorithm, back_propagation
from visualization import visualize_network

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Neural Network Implementation')
    parser.add_argument('--learning_rate', type=float, default=0.3, help='Learning rate (default: 0.3)')
    parser.add_argument('--epochs', type=int, default=500, help='Number of training epochs (default: 500)')
    parser.add_argument('--hidden_neurons', type=int, default=5, help='Number of hidden neurons (default: 5)')
    parser.add_argument('--folds', type=int, default=5, help='Number of cross-validation folds (default: 5)')
    parser.add_argument('--dataset', type=str, default='seeds_dataset.csv', help='Dataset file path (default: seeds_dataset.csv)')
    parser.add_argument('--visualize', action='store_true', help='Run in visualization mode')
    
    args = parser.parse_args()
    
    if args.visualize:
        run_visualization_mode(args.learning_rate, args.epochs)
    else:
        run_training_mode(args.dataset, args.learning_rate, args.epochs, args.hidden_neurons, args.folds)

def run_training_mode(dataset_path, learning_rate, n_epoch, n_hidden, n_folds):
    print(f"Neural Network Training with parameters:")
    print(f"  - Learning rate: {learning_rate}")
    print(f"  - Epochs: {n_epoch}")
    print(f"  - Hidden neurons: {n_hidden}")
    print(f"  - Cross-validation folds: {n_folds}")
    print(f"  - Dataset: {dataset_path}")
    print("\nLoading and preparing data...")
    
    # Load and prepare data
    processor = DataProcessor()
    dataset = processor.load_csv(dataset_path)
    
    # Convert string class values to integers
    processor.str_column_to_int(dataset, len(dataset[0])-1)
    
    # Normalize input variables
    processor.normalize_dataset(dataset)
    
    # Evaluate algorithm
    n_inputs = len(dataset[0]) - 1
    n_outputs = len(set(row[-1] for row in dataset))
    
    print(f"Dataset loaded: {len(dataset)} samples, {n_inputs} features, {n_outputs} classes")
    print("\nStarting cross-validation...")
    
    scores = evaluate_algorithm(dataset, back_propagation, n_folds, learning_rate, n_epoch, n_hidden, n_inputs, n_outputs)
    
    print('\nScores: %s' % scores)
    print('Mean Accuracy: %.3f%%' % (sum(scores)/float(len(scores))))

def run_visualization_mode(learning_rate, n_epoch):
    print("Neural Network Visualization Mode")
    
    # Create a small dataset for visualization
    dataset = [
        [2.7810836, 2.550537003, 0],
        [1.465489372, 2.362125076, 0],
        [3.396561688, 4.400293529, 0],
        [1.38807019, 1.850220317, 0],
        [3.06407232, 3.005305973, 0],
        [7.627531214, 2.759262235, 1],
        [5.332441248, 2.088626775, 1],
        [6.922596716, 1.77106367, 1],
        [8.675418651, -0.242068655, 1],
        [7.673756466, 3.508563011, 1]
    ]
    
    n_inputs = len(dataset[0]) - 1
    n_outputs = len(set(row[-1] for row in dataset))
    n_hidden = 2
    
    network = NeuralNetwork(n_inputs, n_hidden, n_outputs)
    visualize_network(network, dataset, learning_rate, n_epoch)

if __name__ == "__main__":
    main()