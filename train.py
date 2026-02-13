from parse import load, plot
from predict import estimate_price
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


class Var:
    def __init__(self, l_rate: float, iter: int, data:  pd.DataFrame):
        """Initialize the variables needed for linear regression training.
            Args:
                l_rate (float): Learning rate for gradient descent
                iter (int): Number of iterations for training
                data (pd.DataFrame): Training dataset containing km and price"""
        self.l_rate = l_rate
        self.iter = iter
        self.km, self.price = plot(data)
        self.m = len(self.km)
        self.t0 = 0
        self.t1 = 0
        self.filename = "Theta"
        self.create_file()

    def create_file(self):
        """Create the Theta file, to save Theta0 and Theta1"""
        with open(self.filename, 'w') as file:
            file.write('Theta0 = 0\nTheta1 = 0')
            print("File theta is create")

    def save_theta(self):
        """Save the value of Theta0 and Theta1 in the 'Theta' file"""
        self.t0 = float(self.t0.item())
        self.t1 = float(self.t1.item())
        with open(self.filename, 'w') as file:
            file.write(f"Theta0 = {self.t0}\nTheta1 = {self.t1}")

    def normalize_data(self):
        """Normalize the data km and price and prevent overflow
           and work with lower value to increase the speed's model"""
        self.km_mean = np.mean(self.km)
        self.km_std = np.std(self.km)
        self.price_mean = np.mean(self.price)
        self.price_std = np.std(self.price)
        self.km_norm = (self.km - self.km_mean) / self.km_std
        self.price_norm = (self.price - self.price_mean) / self.price_std

    def create_tmp_t0(self, km_norm, price_norm) -> float:
        """Calculate the temporary theta0 value for gradient descent.
            This represents the y-intercept of the linear regression line.
            Returns:
                float: Temporary theta0 value based on current predictions and actual prices"""
        sum_diff = sum(estimate_price(self.t0, self.t1, x) - y
                      for x, y in zip(km_norm, price_norm))
        tmp_t0 = self.l_rate * (1/self.m) * sum_diff
        return tmp_t0

    def create_tmp_t1(self, km_norm, price_norm) -> float:
        """Calculate the temporary theta1 value for gradient descent.
            This represents the slope of the linear regression line.
            Returns:
                float: Temporary theta1 value based on current predictions and actual prices"""
        sum_diff = sum((estimate_price(self.t0, self.t1, x) - y) * x
                      for x, y in zip(km_norm, price_norm))
        tmp_t1 = self.l_rate * (1/self.m) * sum_diff
        return tmp_t1

    def calculate_cost(self) -> float:
        """Calculate the cost (error) of the model using Mean Squared Error
        Returns:
            float: The cost value representing the model's prediction error"""
        # f(x) = ax + b => t0 * mileage + t1
        predictions = [(self.t1 * x + self.t0) for x in self.km_norm]
        # MSE => Mean Square Error
        cost = sum((pred - actual) ** 2
                   for pred, actual in zip(predictions, self.price_norm)) / (2 * self.m)
        return cost

    def train(self):
        """Training the model using normalized data and denormalizing at the end"""
        self.normalize_data()
        costs = []
        for i in range(self.iter):
            tmp_t0 = self.create_tmp_t0(self.km_norm, self.price_norm)
            tmp_t1 = self.create_tmp_t1(self.km_norm, self.price_norm)
            self.t0 -= tmp_t0
            self.t1 -= tmp_t1

            if i % 100 == 0:
                current_cost = self.calculate_cost()
                costs.append(current_cost)

        self.t0 = self.t0 * self.price_std + self.price_mean
        self.t1 = self.t1 * (self.price_std / self.km_std)
        return costs

    def plot_cost_function(self, costs, iter):
        """Plot the cost_function of the train modele"""
        plt.figure(figsize=(10, 6))
        plt.plot(range(0, iter, 100), costs)
        plt.xlabel('Iterations')
        plt.ylabel('Cost')
        plt.title('Evolution of Cost During Training')
        plt.grid(True)
        plt.show()


def main():
    try:
        data = load("data.csv")
        var = Var(0.0001, 6000, data)
        costs = var.train()
        var.save_theta()
        # var.plot_cost_function(costs, var.iter)

    except TypeError as t:
        print(f"Error : {t}")

if __name__ == "__main__":
    main()
