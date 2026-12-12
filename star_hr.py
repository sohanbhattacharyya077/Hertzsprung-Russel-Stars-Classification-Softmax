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

# Evaluating Hypothesis PMF at training data values
def softmax(X,w):      
    logit=X@w  # each row corr to X[i] (ith training set), contains (un normalized) probabilities wrt each class
    Dr=np.sum(np.exp(logit), axis=1)   # denominator to make sum of probabilities=1
    h=np.zeros((m,nc))    # output : each row (corr to each x (m)) with prob of each class (nc)
    for i in range(len(X)):
        h[i]=np.exp(logit[i])/Dr[i]
    return h

# computing cross entropy loss
def cross_entropy(X,Y,w):
    h=softmax(X,w)
    return np.sum(Y*np.log(h))/len(Y)
print("Initial cost: ", cross_entropy(X,Y,w))


def grad_CEL(X,Y,w):
    H=softmax(X,w)
    return (X.T @ (H-Y))/len(Y)
print("Initial grad: ", grad_CEL(X,Y,w))

learning_rate=0.0001
itn=1000
loss_tracker=[]
def grad_desc(alpha, itn, X,Y,w):    # here input w is initial parameter guess
    for i in range(itn):
        w-=alpha*grad_CEL(X,Y,w)
        loss_tracker.append(cross_entropy(X,Y,w))
    return w

w=grad_desc(learning_rate, itn, X,Y,w)
print(w)







plt.show()
