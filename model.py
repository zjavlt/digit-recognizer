import numpy as np
import pandas as pd

def init_param():
    w1 = np.random.rand(128, 784) - 0.5
    b1 = np.random.rand(128, 1) - 0.5
    w2 = np.random.rand(64, 128) - 0.5
    b2 = np.random.rand(64, 1) - 0.5
    w3 = np.random.rand(10, 64) - 0.5
    b3 = np.random.rand(10, 1) - 0.5
    return w1, b1, w2, b2, w3, b3

def reLU(z):
    return np.maximum(0, z)

def softmax(z):
    exp_z = np.exp(z)
    softmax = exp_z / np.sum(exp_z, axis=0, keepdims=True)

    return softmax

def forward_prop(w1, b1, w2, b2, w3, b3, X):
    z1 = np.dot(w1, X) + b1
    a1 = reLU(z1)
    z2 = np.dot(w2, a1) + b2
    a2 = reLU(z2)
    z3 = np.dot(w3, a2) + b3
    a3 = softmax(z3)

    return z1, a1, z2, a2, z3, a3

def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y

def derive_ReLU(z):
    return z > 0

def backward_prop(z1, a1, z2, a2, z3, a3, w2, w3, X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dz3 = a3 - one_hot_Y
    dw3 = (1/m) * np.dot(dz3, a2.T)
    db3 = (1/m) * np.sum(dz3, axis=1, keepdims=True)
    dz2 = np.dot(w3.T, dz3) * derive_ReLU(z2)
    dw2 = (1/m) * np.dot(dz2, a1.T)
    db2 = (1/m) * np.sum(dz2, axis=1, keepdims=True)
    dz1 = np.dot(w2.T, dz2) * derive_ReLU(z1)
    dw1 = (1/m) * np.dot(dz1, X.T)
    db1 = (1/m) * np.sum(dz1, axis=1, keepdims=True)
    return dw1, db1, dw2, db2, dw3, db3

def update_param(w1, b1, w2, b2, w3, b3, dw1, db1, dw2, db2, dw3, db3, rate):
    w1 = w1 - rate * dw1
    b1 = b1 - rate * db1
    w2 = w2 - rate * dw2
    b2 = b2 - rate * db2
    w3 = w3 - rate * dw3
    b3 = b3 - rate * db3
    return w1, b1, w2, b2, w3, b3

def gradient_descent(X, Y, iter, rate):
    w1, b1, w2, b2, w3, b3 = init_param()
    for i in range(iter):
        z1, a1, z2, a2, z3, a3 = forward_prop(w1, b1, w2, b2, w3, b3, X)
        dw1, db1, dw2, db2, dw3, db3 = backward_prop(z1, a1, z2, a2, z3, a3, w2, w3, X, Y)
        w1, b1, w2, b2, w3, b3 = update_param(w1, b1, w2, b2, w3, b3, dw1, db1, dw2, db2, dw3, db3, rate)
        if i % 10 == 0:
            print("Iteration number: " + str(i))
            print("Accuracty: " + str(get_accuracy(get_prediction(a3), Y)))
    return w1, b1, w2, b2, w3, b3
def get_prediction(a3):
    return np.argmax(a3, 0)

def get_accuracy(prediction, Y):
    print(prediction, Y)
    return np.sum(prediction == Y) / Y.size

def train():
    data = pd.read_csv("train.csv")

    data.head()

    data = np.array(data)

    m, n = data.shape

    np.random.shuffle(data)

    data_dev = data[0:1000].T

    Y_dev = data_dev[0]
    X_dev = data_dev[1:n]/255. # prevent overflow

    data_train = data[1000:m].T
    Y_train = data_train[0]
    X_train = data_train[1:n]/255.

    print(X_train[:, 0].shape)

    w1, b1, w2, b2, w3, b3 = gradient_descent(X_train, Y_train, iter=1000, rate=0.1)

    np.savez('my_model_weights.npz', 
            w1=w1, b1=b1, 
            w2=w2, b2=b2, 
            w3=w3, b3=b3)
    
def main():
    train()

if __name__ == "__main__": 
    main()