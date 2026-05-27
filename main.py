import numpy as np
import matplotlib.pyplot as plt 


# Training Data 

# House features (area in m2) 
house_area = np.array([50, 60, 80, 100, 120, 150])  

# Target values (price in thousand SAR)
house_price = np.array([200, 240, 320, 400, 480, 600])


# Functions

def compute_loss(y_true, y_pred):
    "mean squared error (MSE) loss function"
    return np.mean((y_pred - y_true) ** 2)


def predict(x, w, b):
    "linear Regression model: price = w*x + b"
    return w * x + b


def gradient_descent(x, y, w, b, learning_rate, epochs):
    "train the model using gradient descent algorithm"
    n = len(x)
    losses = []

    for i in range(epochs):

        # Predict current values
        y_pred = predict(x, w, b)

        # compute loss
        loss = compute_loss(y, y_pred)
        losses.append(loss)

        # compute gradients
        dw = (1/n) * np.sum((y_pred - y) * x)
        db = (1/n) * np.sum(y_pred - y)

        # update parameters
        w = w - learning_rate * dw
        b = b - learning_rate * db

    return w, b, losses


# training setup
w = 0
b = 0

learning_rate = 0.0001
epochs = 1000


# train model 
w, b, losses = gradient_descent(
    house_area, house_price, w, b, learning_rate, epochs
)


# results
print("final weight (w):", w)
print("final bias (b):", b)

# final predictions 
y_pred_final = predict(house_area, w, b)
mse = compute_loss(house_price, y_pred_final)

print("Mean squared Error (MSE):", mse)


# Visualization (Data + Regression line)

plt.figure(figsize=(8, 5))

# Actual data points
plt.scatter(house_area, house_price,
            color="blue",
            label="Actual House Prices")


# Before training (bad model)
plt.plot(house_area, predict(house_area, 0, 0),
         color="gray", linestyle="dashed", label="Before Training")

# After training (learned model)
plt.plot(house_area, y_pred_final,
         color="red", label="After Training")


plt.title("House Price Prediction using Linear Regression")
plt.xlabel("House Area (m2)")
plt.ylabel("House Price (Thousand SAR)")
plt.legend()
plt.grid()
plt.show()


# Loss Curve

plt.figure(figsize=(8, 5))
plt.plot(losses)

plt.title("Training Loss Over Time")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error (MSE)")
plt.grid()
plt.show()


# Prediction Example

test_area = 110  # m²
predicted_price = predict(test_area, w, b)

print(f"Predicted house price for {test_area} m² = {predicted_price:.2f} K SAR")
