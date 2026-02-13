# 🚗 ft_linear_regression

A Python implementation of **linear regression** from scratch to predict car prices based on mileage using **gradient descent** optimization.

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Machine Learning](https://img.shields.io/badge/ML-Linear%20Regression-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Usage](#-usage)
  - [Training the Model](#1-training-the-model)
  - [Making Predictions](#2-making-predictions)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
  - [Algorithm Details](#algorithm-details)
  - [Gradient Descent](#gradient-descent)
  - [Data Normalization](#data-normalization)
- [Dataset](#-dataset)
- [Hyperparameter Tuning](#-hyperparameter-tuning)
- [Technical Details](#-technical-details)
- [Example Output](#-example-output)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

This project implements **supervised learning** using linear regression to predict the price of a car based on its mileage. The model is trained using gradient descent optimization with normalized data to ensure efficient convergence and avoid numerical overflow.

The implementation includes:
- Custom gradient descent algorithm
- Data normalization for better performance
- Cost function tracking
- Model persistence (saving/loading theta parameters)

---

## ✨ Features

- ✅ **Linear Regression from Scratch** - No ML libraries like scikit-learn
- ✅ **Gradient Descent Optimization** - Efficient parameter learning
- ✅ **Data Normalization** - Prevents overflow and speeds up training
- ✅ **Cost Function Visualization** - Track model improvement over iterations
- ✅ **Model Persistence** - Save and load trained parameters
- ✅ **Interactive Predictions** - Easy-to-use prediction interface
- ✅ **Hyperparameter Tuning** - Documented tuning process

---

## 📦 Prerequisites

- **Python 3.x** (tested with Python 3.12+)
- **pip** (Python package manager)

### Required Libraries

```bash
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
```

---

## 🔧 Installation

1. **Clone the repository**

```bash
git clone https://github.com/Loethil/ft_linear_regression.git
cd ft_linear_regression
```

2. **Install dependencies**

```bash
pip install pandas numpy matplotlib
```

Or using `pip3`:

```bash
pip3 install pandas numpy matplotlib
```

---

## 🚀 Usage

### 1. Training the Model

Train the linear regression model on the car price dataset:

```bash
python train.py
```

**Output:**
```
File theta is create
```

This will:
- Load the training data from `data.csv`
- Normalize the data (mileage and price)
- Train the model using gradient descent (6000 iterations)
- Save the learned parameters (theta0 and theta1) to a file called `Theta`

### 2. Making Predictions

Once the model is trained, you can predict car prices based on mileage:

```bash
python predict.py
```

**Example:**
```
Mileage : 50000
5592.10
```

The program will:
- Load the trained parameters from the `Theta` file
- Prompt you to enter a mileage value
- Calculate and display the estimated price

**Note:** If the `Theta` file doesn't exist, the model will predict using default parameters (theta0=0, theta1=0), which will return 0.

---

## 📁 Project Structure

```
ft_linear_regression/
├── train.py          # Training script - implements gradient descent
├── predict.py        # Prediction script - estimates prices
├── parse.py          # Utility functions for data loading and parsing
├── data.csv          # Training dataset (mileage, price)
├── Theta             # Saved model parameters (generated locally, not in git)
├── README.md         # This file
└── .gitignore        # Git ignore rules
```

**Note:** The `Theta` file is generated locally when you run `train.py` and is excluded from version control (listed in `.gitignore`). You need to train the model first to create this file.

### File Descriptions

| File | Description |
|------|-------------|
| `train.py` | Main training module with the `Var` class that implements gradient descent, cost calculation, and data normalization |
| `predict.py` | Prediction module that loads trained parameters and estimates prices |
| `parse.py` | Helper functions for loading CSV data, plotting, and parsing user input |
| `data.csv` | Training dataset containing 24 samples of car mileage and prices |
| `Theta` | Storage file for trained parameters (theta0 and theta1) - generated locally, not tracked in git |

---

## 🧠 How It Works

### Algorithm Details

This project implements **supervised learning** using linear regression:

**1. Dataset**: Contains two variables
   - **Features (X)**: Car mileage in kilometers
   - **Target (Y)**: Car price

**2. Model**: Linear function
   ```
   f(x) = θ₀ + θ₁ × x
   ```
   - `θ₀` (theta0): Intercept (base price)
   - `θ₁` (theta1): Slope (price change per km)

**3. Cost Function**: Mean Squared Error (MSE)
   ```
   J(θ₀, θ₁) = (1/2m) × Σ(f(x⁽ⁱ⁾) - y⁽ⁱ⁾)²
   ```
   - Measures the average squared difference between predictions and actual values
   - Lower cost = better model fit

**4. Optimization**: Gradient Descent
   ```
   θ₀ := θ₀ - α × (1/m) × Σ(f(x⁽ⁱ⁾) - y⁽ⁱ⁾)
   θ₁ := θ₁ - α × (1/m) × Σ((f(x⁽ⁱ⁾) - y⁽ⁱ⁾) × x⁽ⁱ⁾)
   ```
   - `α` (alpha): Learning rate (controls step size)
   - `m`: Number of training examples

### Gradient Descent

The gradient descent algorithm iteratively updates the parameters to minimize the cost function:

1. Initialize `θ₀` and `θ₁` to 0
2. For each iteration:
   - Calculate predictions for all training examples
   - Compute the cost (error)
   - Calculate gradients (partial derivatives)
   - Update parameters in the direction that reduces cost
3. Repeat until convergence or max iterations

### Data Normalization

To prevent numerical overflow and speed up convergence, the data is normalized using **standardization**:

```
x_normalized = (x - mean(x)) / std(x)
```

After training, the parameters are denormalized to work with original values:

```
θ₀_final = θ₀_norm × std(price) + mean(price)
θ₁_final = θ₁_norm × (std(price) / std(km))
```

---

## 📊 Dataset

The dataset (`data.csv`) contains 24 records of used car data with two columns:

| Column | Description | Range |
|--------|-------------|-------|
| `km` | Car mileage in kilometers | 22,899 - 240,000 km |
| `price` | Car price in currency units | 3,650 - 8,290 |

**Relationship**: As mileage increases, the price generally decreases (negative correlation).

**Sample Data:**
```csv
km,price
240000,3650
139800,3800
150500,4400
...
```

---

## 🎛️ Hyperparameter Tuning

The model's performance depends on two hyperparameters:

- **Learning Rate (α)**: Controls step size in gradient descent
- **Iterations**: Number of training steps

### Tuning Results (for 240,000 km mileage)

| Learning Rate | Iterations | Predicted Price | Notes |
|--------------|------------|----------------|-------|
| 0.1 | 1000 | 526.15 | Converges quickly |
| 0.1 | 2000-3000 | 526.15 | No improvement |
| 0.01 | 1000 | 526.40 | Slightly worse |
| 0.01 | 2000 | 526.15 | Converges |
| 0.001 | 500 | 4046.59 | Too few iterations |
| 0.001 | 1000 | 2660.87 | Still converging |
| 0.001 | 3000 | 814.76 | Better |
| **0.0001** | **6000** | **3712.28** | **✓ Selected** |

**Chosen Configuration:**
- Learning Rate: `0.0001`
- Iterations: `6000`

This configuration provides stable convergence without overshooting.

---

## 🔬 Technical Details

### Dependencies

```python
# Core libraries
import pandas as pd      # Data manipulation
import numpy as np       # Numerical computations
import matplotlib.pyplot as plt  # Visualization
```

### Key Functions

**train.py:**
- `Var.__init__()`: Initialize training parameters
- `Var.normalize_data()`: Standardize features and target
- `Var.create_tmp_t0()`: Calculate theta0 gradient
- `Var.create_tmp_t1()`: Calculate theta1 gradient
- `Var.calculate_cost()`: Compute MSE cost
- `Var.train()`: Main training loop
- `Var.save_theta()`: Persist model parameters

**predict.py:**
- `estimate_price(theta0, theta1, mileage)`: Predict price for given mileage

**parse.py:**
- `load(path)`: Load CSV data into DataFrame
- `plot(data)`: Visualize data (optional)
- `get_theta()`: Load saved parameters
- `parse_input()`: Get mileage input from user

---

## 📈 Example Output

### Training

```bash
$ python train.py
File theta is create
```

**Generated `Theta` file:**
```
Theta0 = 6255.464409220316
Theta1 = -0.013267193439695778
```

### Prediction Examples

```bash
$ python predict.py
Mileage : 50000
5592.10

$ python predict.py
Mileage : 100000
4928.74

$ python predict.py
Mileage : 150000
4265.38

$ python predict.py
Mileage : 240000
3071.45
```

**Interpretation:**
- A car with 50,000 km is estimated at ~5,592 units
- A car with 240,000 km is estimated at ~3,071 units
- Each additional km reduces the price by ~0.0133 units

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

To contribute:
1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is part of the 42 school curriculum.

---

## 👤 Author

**Loethil**
- GitHub: [@Loethil](https://github.com/Loethil)

---

## 🙏 Acknowledgments

- 42 School for the project specifications
- The machine learning community for gradient descent algorithms
- Contributors and reviewers

---

**Made with ❤️ for 42 School**
