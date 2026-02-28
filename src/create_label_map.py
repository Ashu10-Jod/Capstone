import numpy as np
import string
import os

labels = list(string.ascii_uppercase)

label_map = {i: label for i, label in enumerate(labels)}

os.makedirs("data/processed", exist_ok=True)
np.save("data/processed/label_map.npy", label_map)

print("label_map.npy created successfully")
