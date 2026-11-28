import numpy as np

x1 = 0.5
x2 = 0.4
y = 10

w11,w12,b1 = 0.20, -0.10, 0.05
w21,w22,b2 = -0.15, 0.25, -0.05
v1,v2,c = 0.30, -0.20, 9.50

z1 = w11*x1 +w12*x2 +b1
z2 = w21*x1 +w22*x2 +b2

h1 = np.tanh(z1)
h2 = np.tanh(z2)

y_hat = v1*h1 + v2*h2 + c

sq_err = (y_hat - y)**2

print("Immediate Numerical Results:")
print(f"z1: {z1}")
print(f"z2: {z2}")
print(f"h1: {h1}")
print(f"h2: {h2}")
print(f"y_hat: {y_hat}")
print(f"Square Error: {sq_err}")
