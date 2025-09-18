#!/usr/bin/env python3

from neural_network import NeuralNetwork

def evaluate_algorithm(dataset, algorithm, n_folds, *args):
    """Evaluate algorithm using cross-validation"""
    from data_processor import DataProcessor
    
    # Split data into k folds
    processor = DataProcessor()
    folds = processor.cross_validation_split(dataset, n_folds)
    
    scores = []
    fold_idx = 1
    
    # For each fold
    for fold in folds:
        # Prepare training and test sets
        train_set = list(folds)
        train_set.remove(fold)
        train_set = sum(train_set, [])  # Flatten list of lists
        test_set = list(fold)
        
        print(f"\nTraining on fold {fold_idx}/{n_folds} with {len(train_set)} samples...")
        
        # Train and test model
        predicted = algorithm(train_set, test_set, *args)
        
        # Calculate accuracy
        actual = [row[-1] for row in test_set]
        accuracy = calculate_accuracy(actual, predicted)
        scores.append(accuracy)
        
        print(f"Fold {fold_idx} accuracy: {accuracy:.2f}%")
        fold_idx += 1
    
    return scores

def back_propagation(train, test, learning_rate, n_epoch, n_hidden, n_inputs, n_outputs):
    """Back Propagation Algorithm With Stochastic Gradient Descent"""
    # Initialize network
    network = NeuralNetwork(n_inputs, n_hidden, n_outputs)
    
    # Train network
    network.train(train, learning_rate, n_epoch)
    
    # Make predictions
    predictions = []
    for row in test:
        prediction = network.predict(row[:-1])
        predictions.append(prediction)
    
    return predictions

def calculate_accuracy(actual, predicted):
    """Calculate percentage accuracy"""
    correct = sum(1 for i in range(len(actual)) if actual[i] == predicted[i])
    return (correct / float(len(actual))) * 100.0