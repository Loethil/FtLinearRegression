import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def load(path: str) -> pd.DataFrame:
    """Load a DataBase with a path (str) and return it
       Raise:
           TypeError()"""

    if not isinstance(path, str):
        raise TypeError("Bad argument type -> need path: str")
    dt = pd.read_csv(path)
    return dt


def plot(data: pd.DataFrame):
    """plot the dataBase give in parameter and display it into a graph.
    Raise:
    TypeError if the data arg is not a DataBase-"""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Bad argument type -> need data: pd.DataFrame")
    km = data.iloc[0:, 0].values.astype(int)
    price = data.iloc[0:, 1].values.astype(int)
    price[::-1].sort()
    km.sort()
    plt.xlabel("Kilometers")
    plt.ylabel("Price")
    plt.plot(km, price, marker='o')
    plt.show()
    return km.reshape(len(km), 1), price.reshape(len(price), 1)


def parse_input() -> int:
    """Get the input from the user and cast it to int.
    Raise:
    -ValueError if int() failed : int is required in input.\n
    Return:\n
    -input give by the user cast in int."""

    print("Mielage : ", end='')
    temp_input = input()
    try:
        temp_input = int(temp_input)
    except ValueError as v:
        raise ValueError("Bad input need int.")
    return temp_input


def get_theta():
    """Get Theta from file Theta
    Return:
        Theta0 and Theta1 -> float"""
    t0 = 0
    t1 = 0
    try:
        with open("Theta", "r") as file:
            var = file.read().splitlines()
            for i in var:
                if (i.find("Theta0 =") == 0):
                    tmp = i.split(" = ")
                    t0 = float(tmp[1])
                elif (i.find("Theta1 =") == 0):
                    tmp = i.split(" = ")
                    t1 = float(tmp[1])
            if (t0 == None or t1 == None):
                raise SyntaxError("File corrupted or missing t0 or\\and t1")
        return t0, t1
    except FileNotFoundError as f:
        return t0, t1
