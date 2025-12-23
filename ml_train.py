import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import time

def extract_features(data_dir):
    print("Preparing for feature extraction...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load Dataset
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Load Pre-trained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # Remove the final classification layer to get features
    model = nn.Sequential(*list(model.children())[:-1])
    model = model.to(device)
    model.eval()

    features = []
    labels = []

    print("Extracting features from images...")
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            output = model(inputs)
            # Flatten the output: (batch_size, 512, 1, 1) -> (batch_size, 512)
            output = output.view(output.size(0), -1)
            
            features.append(output.cpu().numpy())
            labels.append(targets.numpy())

    features = np.vstack(features)
    labels = np.concatenate(labels)
    
    print(f"Extracted features shape: {features.shape}")
    return features, labels, dataset.classes

def train_and_evaluate(features, labels, class_names):
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print("-" * 30)

    models_dict = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel='linear'),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    results = {}

    for name, model in models_dict.items():
        print(f"Training {name}...")
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Training Time: {train_time:.2f}s")
        print("-" * 30)
        
        results[name] = accuracy

    return results

if __name__ == "__main__":
    data_dir = 'd:/Flower-Dataset-main/Flower-Dataset-main'
    
    # 1. Extract Features
    features, labels, class_names = extract_features(data_dir)
    
    # 2. Train and Evaluate Models
    train_and_evaluate(features, labels, class_names)
