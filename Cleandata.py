import os
import shutil

def clean_dataset(root_dir, valid_exts=('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')):
    """
    Cleans dataset directory by:
    - Removing non-image files
    - Removing unwanted folders (like __pycache__)
    """

    for subdir, dirs, files in os.walk(root_dir):
        # Remove unwanted folders
        for d in dirs:
            if d.lower() == "__pycache__":
                folder_path = os.path.join(subdir, d)
                print(f"Removing folder: {folder_path}")
                shutil.rmtree(folder_path)

        # Remove non-image files
        for f in files:
            file_path = os.path.join(subdir, f)
            if not f.lower().endswith(valid_exts):
                print(f"Removing non-image file: {file_path}")
                os.remove(file_path)

    print("✅ Dataset cleaned successfully!")

# Example usage:
data_dir = r"D:\Flower-Dataset-main\Flower-Dataset-main\train"
clean_dataset(data_dir)