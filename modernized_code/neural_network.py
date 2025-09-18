#!/usr/bin/env python3

import numpy as np
from math import exp
from random import random

class Neuron:
    def __init__(self, n_inputs):
        self.weights = [random() for _ in range(n_inputs + 1)]  # +1 for bias weight
        self.activation = 0.0
        self.output = 0.0
        self.delta = 0.0
    
    def activate(self, inputs):
        # Add bias input of 1
        inputs_with_bias = [1.0] + inputs
        
        # Calculate activation (weighted sum)
        self.activation = sum(w * x for w, x in zip(self.weights, inputs_with_bias))
        
        # Apply sigmoid activation function
        self.output = 1.0 / (1.0 + exp(-self.activation))
        
        return self.output

class NeuralNetwork:
    def __init__(self, n_inputs, n_hidden, n_outputs):
        # Initialize network structure
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs
        
        # Create hidden layer
        self.hidden_layer = [Neuron(n_inputs) for _ in range(n_hidden)]
        
        # Create output layer
        self.output_layer = [Neuron(n_hidden) for _ in range(n_outputs)]
    
    def forward_propagate(self, inputs):
        # Propagate inputs through hidden layer
        hidden_outputs = [neuron.activate(inputs) for neuron in self.hidden_layer]
        
        # Propagate hidden layer outputs to output layer
        outputs = [neuron.activate(hidden_outputs) for neuron in self.output_layer]
        
        return outputs
    
    def backward_propagate_error(self, expected):
        # Update output layer error terms
        for i, neuron in enumerate(self.output_layer):
            error = expected[i] - neuron.output
            neuron.delta = error * neuron.output * (1.0 - neuron.output)
        
        # Update hidden layer error terms
        for i, neuron in enumerate(self.hidden_layer):
            error = sum(output_neuron.weights[i+1] * output_neuron.delta 
                       for output_neuron in self.output_layer)
            neuron.delta = error * neuron.output * (1.0 - neuron.output)
    
    def update_weights(self, inputs, learning_rate):
        # Update hidden layer weights
        for neuron in self.hidden_layer:
            inputs_with_bias = [1.0] + inputs
            for i, input_val in enumerate(inputs_with_bias):
                neuron.weights[i] += learning_rate * neuron.delta * input_val
        
        # Update output layer weights
        hidden_outputs = [neuron.output for neuron in self.hidden_layer]
        for neuron in self.output_layer:
            hidden_outputs_with_bias = [1.0] + hidden_outputs
            for i, hidden_output in enumerate(hidden_outputs_with_bias):
                neuron.weights[i] += learning_rate * neuron.delta * hidden_output
    
    def train(self, training_data, learning_rate, n_epoch, verbose=True):
        for epoch in range(n_epoch):
            sum_error = 0.0
            for row in training_data:
                # Split row into inputs and expected outputs
                inputs = row[:-1]
                expected = [0 for _ in range(self.n_outputs)]
                expected[int(row[-1])] = 1  # One-hot encoding
                
                # Forward propagate
                outputs = self.forward_propagate(inputs)
                
                # Calculate error
                sum_error += sum((expected[i] - outputs[i])**2 for i in range(len(expected)))
                
                # Backward propagate error
                self.backward_propagate_error(expected)
                
                # Update weights
                self.update_weights(inputs, learning_rate)
            
            # Print progress
            if verbose and (epoch == 0 or (epoch+1) % 100 == 0):
                print(f'Epoch={epoch+1}, Learning Rate={learning_rate:.3f}, Error={sum_error:.3f}')
    
    def predict(self, inputs):
        outputs = self.forward_propagate(inputs)
        return outputs.index(max(outputs))
    
    def print_network(self):
        print('Neural Network Structure:')
        print('Hidden Layer:')
        for i, neuron in enumerate(self.hidden_layer):
            print(f'  Neuron {i+1}: weights={neuron.weights}')
        
        print('Output Layer:')
        for i, neuron in enumerate(self.output_layer):
            print(f'  Neuron {i+1}: weights={neuron.weights}')