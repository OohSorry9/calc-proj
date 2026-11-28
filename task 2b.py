import numpy as np

# 1. Inputs, target, and initial parameters
x1, x2, y = 0.50, 0.40, 10.0
w11, w12, b1 = 0.20, -0.10, 0.05
w21, w22, b2 = -0.15, 0.25, -0.05
v1, v2, c = 0.30, -0.20, 9.50

def loss_for_w11(w11_val):
    z1 = w11_val * x1 + w12 * x2 + b1
    z2 = w21 * x1 + w22 * x2 + b2
    h1 = np.tanh(z1)
    h2 = np.tanh(z2)
    y_hat = v1 * h1 + v2 * h2 + c
    return (y_hat - y) ** 2, z1, h1, y_hat

# Base forward pass
L, z1, h1, y_hat = loss_for_w11(w11)

# 2. Analytical chain-rule derivative w.r.t. w11
dL_dy_hat = 2.0 * (y_hat - y)
dy_hat_dh1 = v1
dh1_dz1 = 1.0 - np.tanh(z1) ** 2
dz1_dw11 = x1

dL_dw11 = dL_dy_hat * dy_hat_dh1 * dh1_dz1 * dz1_dw11

# 3. Central finite-difference approximation
eps = 1e-5
L_plus, _, _, _ = loss_for_w11(w11 + eps)
L_minus, _, _, _ = loss_for_w11(w11 - eps)
fd_central = (L_plus - L_minus) / (2.0 * eps)



print(f"Analytical dL/dw11 : {dL_dw11:.10f}")
print(f"Central FD (eps={eps}): {fd_central:.10f}")
print(f"Absolute difference: {abs(dL_dw11 - fd_central):.2e}")
