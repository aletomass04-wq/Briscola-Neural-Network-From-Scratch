import numpy as np
def gradient_check(net, X, mask, eps=1e-5):
    rng = np.random.default_rng(0)
    probs = net.forward(X, mask)
    C = rng.normal(size=probs.shape)

    def loss():
        return np.sum(net.forward(X, mask) * C)

    # gradiente analitico (nu=0 -> i pesi non vengono toccati)
    net.forward(X, mask)
    net.backward(0.0, C)

    layers = [net.layer_1, net.layer_2, net.layer_3]
    worst = 0.0
    for i, layer in enumerate(layers, start=1):
        for nome, P, dP in (("W", layer.W, layer.dW), ("b", layer.b, layer.db)):
            analitico = dP.copy()
            numerico = np.zeros_like(P)
            it = np.nditer(P, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = P[idx]
                P[idx] = orig + eps
                lp = loss()
                P[idx] = orig - eps
                lm = loss()
                P[idx] = orig
                numerico[idx] = (lp - lm) / (2 * eps)
                it.iternext()
            err = np.abs(analitico - numerico).max() / max(
                np.abs(analitico).max() + np.abs(numerico).max(), 1e-12
            )
            worst = max(worst, err)
            print(f"layer_{i}.{nome}: errore relativo = {err:.2e}")
    return worst