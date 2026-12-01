# Taken from https://en.wikipedia.org/wiki/Jacobi_method

import numpy as np

ITERATION_LIMIT = 100

N = 20000
A = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if i == j:
            A[i][j] = 1.0 + N
        else:
            A[i][j] = 1.0 / (i + j + 1)
b = np.zeros(N)
for i in range(N):
    b[i] = i

# Prints the Equation System
# print("System:")
# for i in range(A.shape[0]):
#     row = [f"{A[i, j]}*x{j + 1}" for j in range(A.shape[1])]
#     print(f'{" + ".join(row)} = {b[i]}')
# print()

x = np.zeros_like(b)

for it_count in range(ITERATION_LIMIT):
    if it_count != 0:
        print(f"Iteration {it_count}: {x}")
    x_new = np.zeros_like(x)

    for i in range(A.shape[0]):
        s1 = np.dot(A[i, :i], x[:i])
        s2 = np.dot(A[i, i + 1:], x[i + 1:])
        x_new[i] = (b[i] - s1 - s2) / A[i, i]
        # if x_new[i] == x_new[i-1]:
        #   break

    if np.allclose(x, x_new, atol=1e-10, rtol=0.):
        break

    x = x_new

# Read from file jacobi.dat
file = open("ref/ref_jacobi_20000.dat", "r")
lines = file.readlines()
file.close()

print("Checking the solution...")
for i in range(N):
    if (abs(float(lines[i]) - x[i]) > 1e-6):
        print("ERROR, x[", i, "] = ", x[i], " != ", float(lines[i]))
        break
        exit(1)
    
print("PASS")


# print("Solution: ")
# print(x)
# Doing the dot product of A with x to check if it is equal to b
# error = np.dot(A, x) - b
# if np.allclose(error, np.zeros_like(error), atol=1e-8, rtol=0.):
#     print("PASS")
# else:
#     print("ERROR")
#     print(error)