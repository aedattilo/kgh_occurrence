import numpy as np

a = np.ones((100, 100, 100))
b = np.ones((100, 100, 100))
c = np.ones((100, 100, 100))

d = np.vstack((a, b, c))
print(d.shape)
