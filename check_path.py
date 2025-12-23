import os

path = r"d:/archive (1)/flowers"
print(f"Checking path: {path}")
if os.path.exists(path):
    print("Path exists!")
    print(f"Contents: {os.listdir(path)}")
else:
    print("Path does not exist.")
