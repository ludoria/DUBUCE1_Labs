import numpy as np

def logreg_train(x, Y_):
    # Initialize weights and bias
    n_samples, n_features = x.shape
    w = np.zeros(n_features)
    b = 0.0
    
    # Hyperparameters
    param_delta = 0.01
    num_iterations = 1000
    c = max(Y_) + 1

    
    # Gradient descent
    for i in range(num_iterations):
        scores = np.dot(x, w) + b
        expscores = np.exp(scores)
        
        # nazivnik sofmaksa
        sumexp = np.sum(expscores, axis=1, keepdims=True)

        # logaritmirane vjerojatnosti razreda 
        probs = expscores / sumexp
        logprobs = np.log(probs)

        # gubitak
        loss  = -np.sum(logprobs[range(n_samples), Y_]) / n_samples
        
        # dijagnostički ispis
        if i % 10 == 0:
            print("iteration {}: loss {}".format(i, loss))

        # derivacije komponenata gubitka po mjerama
        dL_ds = ...

        # gradijenti parametara
        grad_W = np.dot(x.T, dL_ds) / n_samples
        grad_b = np.sum(dL_ds, axis=0) / n_samples

        # poboljšani parametri
        W += -param_delta * grad_W
        b += -param_delta * grad_b

    return W, b