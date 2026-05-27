 🏠 Linear Regression from Scratch (NumPy)

This project implements a simple Linear Regression model from scratch using NumPy.
The model predicts house prices based on house area using gradient descent. 

📊 Dataset
* **Input:** House area (m²)
* **Output:** House price (thousand SAR)

⚙️ How it works
The model uses the equation:  
`y = w * x + b`  
* It learns parameters using Gradient Descent.
* It minimizes Mean Squared Error (MSE).

📈 Features
* Linear regression without libraries like Scikit-learn.
* Gradient descent optimization.
* Loss tracking during training.
* Data visualization with Matplotlib.

🔮 Example Prediction
A house with area 110 m² is used as a test input to predict price after training.

🚀 Run the project


📊 Project Results

1. Before Training (Initial Model)
![Before Training](before.png)

2. After Training (Final Regression Line)
![After Training](after.png)


1. Install dependencies:
```bash
pip install numpy matplotlib notebook

```
