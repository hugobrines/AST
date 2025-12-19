import numpy as np

def loss(y, y_hat):
    eps = 1e-15
    y_hat = np.clip(y_hat, eps, 1 - eps)
    loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
    return loss

def forward(X, w, b) :
    return np.dot(X,w) + b

def sigmoid(z) :
    return 1 / (1 + np.exp(-z))

def predict_proba(X, w, b) :
    X = np.array(X)
    z = np.dot(X,w) + b
    return sigmoid(z)

def predict(X, w, b, threshold=0.5) :
    return (predict_proba(X, w, b) >= threshold).astype(int)

def accuracy(y, y_hat) :
    n = len(y)
    sum = 0
    for i in range(n) :
        if y[i] == y_hat[i] :
            sum += 1
    return sum/n

def standardisation(X_train, X_test) :
    
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0
    
    X_train = (X_train - mu) / sigma
    X_val = (X_test - mu) / sigma
    
    return X_train, X_val