import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    # Write code here
    N, D = len(X_train), len(X_train[0])
    k = 2.0 * math.pi
    eps = 1e-9

    unique_classes = set(y_train)

    priors = {}
    mu = {c: [0.0] * D for c in unique_classes}
    var = {c: [0.0] * D for c in unique_classes}
        

    for c in unique_classes:
        
        X_c = [X_train[i] for i in range(N) if y_train[i] == c]
        n_c = len(X_c)
        priors[c] = n_c / len(y_train)

        mu[c]  = [sum(X_c[i][j] for i in range(len(X_c))) / len(X_c) for j in range(D)]
        var[c]    = [sum((X_c[i][j] - mu[c][j]) ** 2.0 for i in range(len(X_c))) / len(X_c) + eps for j in range(D)]

            

    y_pred = []

    for x in X_test:

        posteriors = []
        for c in unique_classes:
            log_posterior = math.log(priors[c])
            for j in range(D):
                log_posterior -= 0.5 * math.log(k*var[c][j])
                log_posterior -= (x[j] - mu[c][j])**2/ (2.0 * var[c][j])

            posteriors.append((c, log_posterior))

        posteriors.sort(key = lambda x:-x[1])
        y_pred.append(posteriors[0][0])

    return y_pred
