import numpy as np

# 1. Inputs, target, and initial parameters
x1, x2, y = 0.50, 0.40, 10.0
w11, w12, b1 = 0.20, -0.10, 0.05
w21, w22, b2 = -0.15, 0.25, -0.05
v1, v2, c = 0.30, -0.20, 9.50

# 2. Forward pass and analytical gradient w.r.t. w11
z1 = w11 * x1 + w12 * x2 + b1
z2 = w21 * x1 + w22 * x2 + b2
h1 = np.tanh(z1)
h2 = np.tanh(z2)
y_hat = v1 * h1 + v2 * h2 + c

dL_dw11 = 2.0 * (y_hat - y) * v1 * (1.0 - np.tanh(z1) ** 2) * x1

# 3. Single gradient-descent update with alpha = 0.10
alpha = 0.10
delta_w11 = -alpha * dL_dw11
w11_new = w11 + delta_w11

print(f"Initial w11 : {w11:.10f}")
print(f"dL/dw11     : {dL_dw11:.10f}")
print(f"Delta w11   : {delta_w11:+.10f}")
print(f"Updated w11 : {w11_new:.10f}")
