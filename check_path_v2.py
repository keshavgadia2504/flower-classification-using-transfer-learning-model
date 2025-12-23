import os

# Try various parent paths
paths_to_check = [
    r"d:/archive (1)",
    r"d:/archive(1)", 
    r"d:/archive",
    r"d:/Flower-Dataset-main",
    r"d:/",
]

for p in paths_to_check:
    print(f"\nChecking: {p}")
    if os.path.exists(p):
        print("EXISTS")
        try:
            print(f"Contents: {os.listdir(p)}")
        except Exception as e:
            print(f"Error listing: {e}")
    else:
        print("DOES NOT EXIST")
