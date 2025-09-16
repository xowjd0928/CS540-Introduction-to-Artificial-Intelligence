import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Get command-line arguments
filename = sys.argv[1]
learning_rate = float(sys.argv[2])
iterations = int(sys.argv[3])

# Read the dataset
data = pd.read_csv(filename)

# Question 2: Visualize Data
def plot_days_vs_year(data):
    year = data['year']
    days = data['days']
    plt.plot(year, days)
    plt.xlabel('Year')
    plt.ylabel('Number of Frozen Days')
    plt.title('Year vs. Number of Frozen Days')
    plt.savefig("data_plot.jpg")
    plt.close()

# Question 3: Data Normalization
def normalize_data(data):
    x = data['year'].values
    y = data['days'].values
    m = np.min(x)
    M = np.max(x)
    x_normalized = (x - m) / (M - m)
    X_normalized = np.column_stack((x_normalized, np.ones_like(x_normalized)))
    print("Q3:")
    print(X_normalized)
    return X_normalized, y, m, M

# Question 4: Closed-Form Solution to Linear Regression
def closed_form_solution(X, y):
    weights = np.linalg.inv(X.T @ X) @ (X.T @ y)
    print("Q4:")
    print(weights)
    return weights

# Mean Squared Error (MSE) Loss function
def compute_mse_loss(X, y, weights):
    predictions = X @ weights
    errors = predictions - y
    return np.mean(errors ** 2) / 2

# Gradient Descent Algorithm
def gradient_descent(X, y, learning_rate, iterations):
    n = len(y)  # Number of data points
    weights = np.zeros(2)  # Initialize weights and bias to zero [w, b]
    losses = []  # Track the loss over time for plotting

    print("Q5a:")  # For output as per the specification

    for t in range(iterations):

        # Print weights every 10 iterations
        if t % 10 == 0:
            print(f"{weights}")

        # Compute predictions
        predictions = X @ weights
        errors = predictions - y

        # Compute the gradient
        gradient = (X.T @ errors) / n

        # Update weights using the gradient and learning rate
        weights -= learning_rate * gradient


        # Compute and store loss for this iteration
        loss = compute_mse_loss(X, y, weights)
        losses.append(loss)

    print(f"Q5b: {learning_rate}")  # Print learning rate
    print(f"Q5c: {iterations}")  # Print number of iterations

    # Plot the loss vs iterations
    plt.plot(range(iterations), losses)
    plt.xlabel('Iteration')
    plt.ylabel('MSE Loss')
    plt.title('Loss vs Iterations')
    plt.savefig("loss_plot.jpg")
    plt.close()

    return weights
# Question 6: Prediction for 2023-2024
def predict_for_year_2023(weights, m, M):
    x_test = 2023
    x_test_normalized = (x_test - m) / (M - m)
    y_pred = weights[0] * x_test_normalized + weights[1]
    print("Q6: " + str(y_pred))

# Question 7: Model Interpretation
def interpret_model(weights):
    sign = ">"
    if weights[0] < 0:
        sign = "<"
    elif weights[0] == 0:
        sign = "="
    
    print("Q7a: " + sign)
    print("Q7b: A positive weight means more recent years have more days, a negative weight means fewer days, and zero means no change.")

# Question 8: Model Limitations and Year Prediction
def predict_no_freeze_year(weights, m, M):
    x_star = (0 - weights[1]) / weights[0] * (M - m) + m
    print("Q8a: " + str(x_star))
    print("Q8b: This prediction assumes a linear trend, but climate patterns are complex and may not follow a simple linear model. Factors like global warming could introduce non-linear effects.")

# Main function to combine everything
def main():
    # Plot days vs year and save the plot
    plot_days_vs_year(data)

    # Normalize the data and get the feature matrix X
    X_normalized, y, m, M = normalize_data(data)

    # Get the closed-form solution weights
    closed_form_weights = closed_form_solution(X_normalized, y)

    # Run gradient descent and plot the loss
    gradient_weights = gradient_descent(X_normalized, y, learning_rate, iterations)

    # Predict the number of days for the year 2023-2024
    predict_for_year_2023(closed_form_weights, m, M)

    # Interpret the model
    interpret_model(closed_form_weights)

    # Predict the year when the lake will no longer freeze
    predict_no_freeze_year(closed_form_weights, m, M)

if __name__ == "__main__":
    main()
