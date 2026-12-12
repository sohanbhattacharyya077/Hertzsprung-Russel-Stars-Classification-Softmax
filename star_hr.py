import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("dataset/Stars.csv")
X=df[["Temperature (K)", "Luminosity (L/Lo)"]].values
y=df["Star type"].values

m,n=X.shape

X[:,1] = np.log10(X[:,1])   # taking log luminosity for HR diagram, as L

# Plotting the data classwise
nc=len(np.unique(y))
print("Classes: ", np.unique(y))    # 6 classes (0-5)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis")

plt.xlabel("Temperature (K)")
plt.ylabel(" log Luminosity (log(L/Lo))")
plt.title("Stellar Classification")
plt.colorbar(label="Star Type")



w=np.zeros((n+1, nc))  # w[0]=bias
X=np.concatenate((np.ones((m,1)),X),axis=1)  # x0=1 for bias term
#constructing label matrix Y:
Y=np.zeros((m,nc))
for i in range(len(y)):
    Y[i][y[i]]=1    # if y=i, i th element of Y is 1, others 0

# we first find our logit ie sum(wixi) for w of all classes, for each x
# then we bring its range to [0,1] using softmax function --> this gives the probability that x belongs to that class

def softmax(X,w):
    logit=X@w  # each row corr to X[i] (ith training set), contains (un normalized) probabilities wrt each class
    









plt.show()
