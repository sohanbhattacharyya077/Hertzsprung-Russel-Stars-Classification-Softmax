import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("dataset/Stars.csv")
X=df[["Temperature (K)", "Luminosity (L/Lo)"]].values
y=df["Star type"].values

m,n=X.shape

X[:,1]=np.log10(X[:,1])   # taking log luminosity for HR diagram, as L
X[:,0]=X[:,0]/1000        # squishing up values to prevent large negative values inside log



# Plotting the data classwise

nc=len(np.unique(y))
print("Classes: ", np.unique(y))    # 6 classes (0-5)

plt.figure(figsize=(10,7))
plt.scatter(X[:, 0], X[:, 1], edgecolors="black", c=y, cmap="magma")

plt.xlabel("Temperature (10^3 K)")
plt.ylabel(" log Luminosity (log(L/Lo))")
plt.title("Stellar Classification")
plt.colorbar(label="Star Type")


# Defining parameters and training sets

w=np.zeros((n+1, nc))  # w[0]=bias
X=np.concatenate((np.ones((m,1)),X),axis=1)  # x0=1 for bias term
#constructing label matrix Y:
Y=np.zeros((m,nc))
for i in range(len(y)):
    Y[i][y[i]]=1    # if y=i, i th element of Y is 1, others 0


# TRAINING

# we first find our logit ie sum(wixi) for w of all classes, for each x
# then we bring its range to [0,1] using softmax function --> this gives the probability that x belongs to that class

# Evaluating Hypothesis PMF at training data values
def softmax(X,w):      
    logit=X@w  # each row corr to X[i] (ith training set), contains (un normalized) probabilities wrt each class
    Dr=np.sum(np.exp(logit), axis=1)   # denominator to make sum of probabilities=1
    h=np.zeros((m,nc))    # output : each row (corr to each x (m)) with prob of each class (nc)
    for i in range(len(X)):
        h[i]=np.exp(logit[i])/Dr[i]
    # exp_logit = np.exp(logit)
    # h = exp_logit / np.sum(exp_logit, axis=1, keepdims=True)
    return h

# computing cross entropy loss
def cross_entropy(X,Y,w):
    h=softmax(X,w)
    return -np.sum(Y*np.log(h))/len(Y)
print("Initial cost: ", cross_entropy(X,Y,w))


def grad_CEL(X,Y,w):
    H=softmax(X,w)
    return (X.T @ (H-Y))/len(Y)
print("Initial grad: ", grad_CEL(X,Y,w))

learning_rate=0.01
itn=20000
loss_tracker=[]
def grad_desc(alpha, itn, X,Y,w):    # here input w is initial parameter guess
    for i in range(itn):
        w-=alpha*grad_CEL(X,Y,w)
        loss_tracker.append(cross_entropy(X,Y,w))
    return w

w=grad_desc(learning_rate, itn, X,Y,w)
print(w)
print("Final cost: ", cross_entropy(X,Y,w))


# Plotting decision boundaries

#############

# our final decision is the class corr to max probability
# decision bdry bw two classes: equal probability for two classes
# solving for classes i and j, pi=pj => sum(wikxk)=sum(wjkxk)
# sum((wi-wj)k . xk)=0

# for i in range(nc):
#     for j in range(i):
#         wd=w[:,i]-w[:,j]
#         if abs(wd[2])>1e-10:  # instead of ==0 to prevent large x2 values
#             x2=(-wd[0]-wd[1]*x1)/wd[2]
#             plt.plot(x1,x2, label=f"Class {i} vs Class {j}")
#         else:     # for vertical / near vertical lines
#             x1_vertical=-wd[0]/wd[1]
#             plt.axvline(x1_vertical, label=f"Class{i} vs Class{j}")

#############


# TESTING and plotting results

Ta=X[:,1].min()-2
Tb=X[:,1].max()+2  # range of plotting
La=X[:,2].min()-2
Lb=X[:,2].max()+2
x1=np.linspace(Ta,Tb,100)
x2=np.linspace(La,Lb,100)

X_plot=np.zeros((len(x1)*len(x2),3))
x0=np.ones(len(x1)*len(x2))
X_plot[:,0]=x0
c=0
for i in x1:   # constructing all sets of plot values
    for j in x2:
        X_plot[c,1]=i
        X_plot[c,2]=j
        c+=1

# since logit is monotonic wrt probability, we will report value with largest logit 
eta=X_plot@w  # logit
pred=np.argmax(eta, axis=1)   # outputs class at which max logit is found

# coloring based on pred (class with max probability)
plt.scatter(X_plot[:,1], X_plot[:,2], c=pred, cmap="magma", alpha=0.1)


# the lines with a high slope make the figure stretch vertically upwrads, which vertically squishes the training data points       
# plt.xlim(X[:, 1].min()-1, X[:, 1].max()+25)   # to accomodate the labels
# plt.ylim(X[:, 2].min()-1, X[:, 2].max()+1)
#print("Ver lines= ", c)

plt.legend()  # to make labels appear

plt.gca().invert_xaxis()    # to get the inverted T axis HR diagram
plt.savefig("results/decision_regions.png", dpi=100, bbox_inches="tight")



# Plotting loss vs iterations 
plt.figure()
plt.plot(loss_tracker)

plt.xlabel("Iterations")
plt.ylabel("Cross-Entropy Loss")
plt.title("Loss Function vs Iterations")
plt.grid()

plt.savefig("results/Cross_Entropy_Loss.png", dpi=100, bbox_inches="tight")

plt.show()
