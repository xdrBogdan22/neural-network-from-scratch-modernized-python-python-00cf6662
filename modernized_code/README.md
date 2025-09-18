# Neural Network Implementation in Python

## Project Overview
This project is a modernized Python implementation of a neural network from scratch, based on a C++ educational tool. It demonstrates neural network concepts without relying on machine learning libraries, making it ideal for educational purposes.

## Architecture
The project implements a feedforward neural network with backpropagation using the following components:

- **Neural Network**: Core implementation of the neural network with configurable layers
- **Data Processing**: Utilities for loading, normalizing, and preparing data
- **Model Evaluation**: Cross-validation and accuracy metrics
- **Visualization**: Optional network visualization capabilities

## Installation Instructions

1. Clone this repository
2. Ensure you have Python 3.7+ installed
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage Examples

### Basic Usage
```python
python main.py
```

This will run the neural network on the seeds dataset with default parameters.

### Custom Parameters
```python
python main.py --learning_rate 0.2 --epochs 1000 --hidden_neurons 10 --folds 10
```

### Visualization Mode
```python
python main.py --visualize
```

## API Documentation

### NeuralNetwork Class
- `__init__(n_inputs, n_hidden, n_outputs)`: Initialize network with specified layer sizes
- `train(training_data, learning_rate, epochs)`: Train the network
- `predict(inputs)`: Make predictions with trained network
- `print_network()`: Display network structure

### DataProcessor Class
- `load_csv(filename)`: Load data from CSV file
- `normalize_dataset(dataset)`: Normalize features to 0-1 range
- `str_column_to_int(dataset, column)`: Convert string column to integer
- `cross_validation_split(dataset, n_folds)`: Split data for cross-validation

## Business Logic Mapping

| Business Requirement | Implementation |
|----------------------|----------------|
| Neural Network Training | `neural_network.py` - NeuralNetwork.train() |
| Data Normalization | `data_processor.py` - DataProcessor.normalize_dataset() |
| Cross-validation | `model_evaluation.py` - evaluate_algorithm() |
| Accuracy Reporting | `model_evaluation.py` - calculate_accuracy() |
| Network Visualization | `visualization.py` - visualize_network() |

## Dependencies
- **numpy**: For efficient numerical operations
- **pandas**: For data handling and CSV operations
- **matplotlib**: For optional visualization features

## Implementation Notes

### Technical Decisions
- Implemented in Python for better readability and accessibility
- Used NumPy for vectorized operations to improve performance
- Maintained educational clarity while modernizing the code structure
- Added command-line interface for easier parameter configuration
- Implemented proper object-oriented design for maintainability

### Design Patterns
- **Factory Pattern**: For creating different network configurations
- **Strategy Pattern**: For different activation functions
- **Observer Pattern**: For monitoring training progress

### Performance Considerations
- The implementation prioritizes clarity over optimization
- For large datasets, consider using mini-batch gradient descent
- The code includes optional progress tracking for long training sessions