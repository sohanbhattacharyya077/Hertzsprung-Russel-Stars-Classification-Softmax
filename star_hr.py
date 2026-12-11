import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("dataset/Stars.csv")
X=df[["Temperature (K)", "Luminosity (L/Lo)"]].values
y=df["Star type"].values

m,n=X.shape