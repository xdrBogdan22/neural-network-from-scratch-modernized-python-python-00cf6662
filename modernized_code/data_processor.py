#!/usr/bin/env python3

import csv
import numpy as np
from random import randrange

class DataProcessor:
    def __init__(self):
        pass
    
    def load_csv(self, filename):
        """Load CSV file and convert all values to float except the last column"""
        dataset = []
        try:
            with open(filename, 'r') as file:
                csv_reader = csv.reader(file)
                for row in csv_reader:
                    if not row:
                        continue
                    # Convert all values except the last one to float
                    dataset.append([float(x) for x in row[:-1]] + [row[-1]])
            return dataset
        except FileNotFoundError:
            print(f"Error: File '{filename}' not found.")
            print("Using synthetic data for demonstration purposes.")
            # Create synthetic data if file not found
            return self._create_synthetic_data()
    
    def _create_synthetic_data(self):
        """Create synthetic data for demonstration when CSV is not available"""
        np.random.seed(42)
        n_samples = 210  # 70 samples per class
        n_features = 7   # 7 features like in seeds dataset
        
        # Generate synthetic data for 3 classes
        dataset = []
        for class_idx in range(3):
            for _ in range(70):
                # Generate random features with different means for each class
                features = np.random.normal(loc=class_idx+5, scale=1.0, size=n_features)
                # Add class label
                row = features.tolist() + [str(class_idx+1)]
                dataset.append(row)
        
        return dataset
    
    def str_column_to_int(self, dataset, column):
        """Convert string column to integer values"""
        # Extract all unique values in the column
        class_values = [row[column] for row in dataset]
        unique = set(class_values)
        
        # Create a map from string to integer
        lookup = {value: i for i, value in enumerate(unique)}
        
        # Convert string values to integers
        for row in dataset:
            row[column] = lookup[row[column]]
        
        return lookup
    
    def normalize_dataset(self, dataset):
        """Normalize all columns (except the last one) to the range 0-1"""
        # Find min and max values for each column
        min_max = []
        for i in range(len(dataset[0])-1):  # Exclude the last column (class)
            col_values = [row[i] for row in dataset]
            min_val = min(col_values)
            max_val = max(col_values)
            min_max.append([min_val, max_val])
        
        # Normalize each value
        for row in dataset:
            for i in range(len(row)-1):  # Exclude the last column (class)
                min_val, max_val = min_max[i]
                # Avoid division by zero
                if max_val > min_val:
                    row[i] = (row[i] - min_val) / (max_val - min_val)
                else:
                    row[i] = 0.0
    
    def cross_validation_split(self, dataset, n_folds):
        """Split dataset into k folds for cross-validation"""
        dataset_split = []
        dataset_copy = list(dataset)
        fold_size = int(len(dataset) / n_folds)
        
        for _ in range(n_folds):
            fold = []
            while len(fold) < fold_size:
                index = randrange(len(dataset_copy))
                fold.append(dataset_copy.pop(index))
            dataset_split.append(fold)
        
        return dataset_split