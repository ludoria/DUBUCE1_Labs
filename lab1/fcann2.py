from data import *

def relu(x):
	return max(0.0, x)

def softmax(X):
    result = []
    for x in X:
        result.append(np.exp(x) / (np.sum(np.exp(x), axis=1, keepdims=True)))
    return result
          

def fcann2_train(W, b, X, Y_, param_niter=100000, param_delta=0.05, param_lambda=1e-3):
    
    #D, N = X.shape
    N = X.shape
    C = max(Y_) + 1

    W1 = W[0]
    b1 = b[0]
    W2 = W[1]
    b2 = b[1]

    for i in range(param_niter):
        S1 = np.dot(W1.T, X) + b1
        h1 = relu(S1)
        S2 = np.dot(h1, W2) + b2
        out = np.exp(S2) / np.sum(np.exp(S2), axis=1, keepdims=True)

        loss = -np.sum(np.log(out)) / N
        S2_grad = out - Y_
        W2_grad = np.dot(S2_grad.T, h1)
        b2_grad = np.sum(S2_grad, axis=0)
        h1_grad = np.dot(S2_grad, W2.T)
        S1_grad = h1_grad * (S1 > 0)
        W1_grad = np.dot(S1_grad.T, X)
        b1_grad = np.sum(S1_grad, axis=0)

        W1 -= param_delta * W1_grad
        b1 -= param_delta * b1_grad
        W2 -= param_delta * W2_grad
        b2 -= param_delta * b2_grad 
    
    return W1, b1, W2, b2

def fcann2_classify(x, y, W, b):
    W1, b1, W2, b2 = fcann2_train(W, b, x, y)
    first_layer = relu(np.dot(x, W1) + b1)
    second_layer = softmax(np.dot(first_layer, W2) + b2)
    return second_layer

def main():
    hidden_layer_dim=5
    X, Y_ = sample_gmm_2d(6, 2, 10)
    
    W = np.random.randn(2, hidden_layer_dim)
    b = np.random.randn(2)

    Y = fcann2_classify(X, Y_, W, b)

    # graph the decision surface
    rect=(np.min(X, axis=0), np.max(X, axis=0))
    graph_surface(Y, rect, offset=0)
    
    # graph the data points
    graph_data(fcann2_classify, Y_, Y, special=[])

    plt.show()

main()
