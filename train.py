import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import time
from pathlib import Path


def create_data_loaders(data_dir, batch_size=16, train_split=0.8, seed=42):
    """Create train and validation data loaders with proper transforms"""
    
    # Inception v3 requires 299x299 input
    train_transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                              saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], 
                           [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], 
                           [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset_full = datasets.ImageFolder(data_dir, transform=train_transform)
    val_dataset_full = datasets.ImageFolder(data_dir, transform=val_transform)
    
    class_names = train_dataset_full.classes
    
    # Create consistent split
    np.random.seed(seed)
    indices = np.random.permutation(len(train_dataset_full))
    split_idx = int(len(train_dataset_full) * train_split)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    # Create subsets
    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 4 on Linux/Mac
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, class_names


def create_inception_model(num_classes, device):
    """Create and configure Inception v3 model for transfer learning"""
    
    # Load pre-trained Inception v3
    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    
    # Freeze early layers (optional - comment out to train all layers)
    for param in list(model.parameters())[:-50]:
        param.requires_grad = False
    
    # Modify auxiliary classifier
    num_ftrs_aux = model.AuxLogits.fc.in_features
    model.AuxLogits.fc = nn.Linear(num_ftrs_aux, num_classes)
    
    # Modify main classifier
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    model = model.to(device)
    
    return model


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    running_corrects = 0
    
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Inception v3 returns InceptionOutputs with logits and aux_logits during training
        outputs = model(inputs)
        
        # Calculate combined loss (main + auxiliary)
        loss1 = criterion(outputs.logits, labels)
        loss2 = criterion(outputs.aux_logits, labels)
        loss = loss1 + 0.4 * loss2  # Weight auxiliary loss by 0.4
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics (use main logits for predictions)
        _, preds = torch.max(outputs.logits, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item()


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # During eval, Inception returns only the main output
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item()


def train_model():
    """Main training function"""
    
    # ==================== Configuration ====================
    CONFIG = {
        'data_dir': r'd:/Flower-Dataset-main/data/train',
        'batch_size': 16,
        'num_epochs': 30,
        'learning_rate': 0.001,
        'train_split': 0.8,
        'seed': 42,
        'save_dir': '.',  # Change to 'checkpoints' for organized structure
    }
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*70)
    print(f"🌸 Flower Classification Training - Inception v3")
    print("="*70)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # Create save directory
    save_path = Path(CONFIG['save_dir'])
    save_path.mkdir(exist_ok=True)
    
    # ==================== Data Loading ====================
    print("Loading dataset...")
    train_loader, val_loader, class_names = create_data_loaders(
        CONFIG['data_dir'],
        batch_size=CONFIG['batch_size'],
        train_split=CONFIG['train_split'],
        seed=CONFIG['seed']
    )
    
    print(f"✓ Classes: {class_names}")
    print(f"✓ Number of classes: {len(class_names)}")
    print(f"✓ Training samples: {len(train_loader.dataset)}")
    print(f"✓ Validation samples: {len(val_loader.dataset)}")
    print()
    
    # ==================== Model Setup ====================
    print("Creating Inception v3 model...")
    model = create_inception_model(len(class_names), device)
    print(f"✓ Model created and moved to {device}")
    print()
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',
        factor=0.1,
        patience=3
    )
    
    # ==================== Training Loop ====================
    best_acc = 0.0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    print("Starting training...")
    print("="*70)
    start_time = time.time()
    
    for epoch in range(CONFIG['num_epochs']):
        print(f"\nEpoch {epoch+1}/{CONFIG['num_epochs']}")
        print("-" * 70)
        
        # Training phase
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        print(f"Train | Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        
        # Validation phase
        val_loss, val_acc = validate_epoch(
            model, val_loader, criterion, device
        )
        print(f"Val   | Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
        
        # Store history
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Learning rate scheduling
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Print if learning rate changed
        if new_lr != old_lr:
            print(f"⚡ Learning rate reduced: {old_lr:.6f} -> {new_lr:.6f}")
        print(f"Learning Rate: {new_lr:.6f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'class_names': class_names
            }
            
            torch.save(checkpoint, save_path / 'best_model.pth')
            print(f"✓ Saved best model (Val Acc: {val_acc:.4f})")
    
    # ==================== Training Complete ====================
    time_elapsed = time.time() - start_time
    print("\n" + "="*70)
    print(f"🎉 Training Complete!")
    print("="*70)
    print(f"Time: {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best Validation Accuracy: {best_acc:.4f}")
    print("="*70)
    
    # ==================== Save Class Names ====================
    class_names_path = save_path / 'class_names.txt'
    with open(class_names_path, 'w') as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    print(f"\n✓ Saved class names to {class_names_path}")
    
    # ==================== Save Training History ====================
    history = {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_acc': train_accs,
        'val_acc': val_accs
    }
    
    try:
        import matplotlib.pyplot as plt
        
        # Plot training history
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(train_losses, label='Train Loss', marker='o')
        ax1.plot(val_losses, label='Val Loss', marker='s')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(train_accs, label='Train Acc', marker='o')
        ax2.plot(val_accs, label='Val Acc', marker='s')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path / 'training_history.png', dpi=150, bbox_inches='tight')
        print(f"✓ Saved training plots to {save_path / 'training_history.png'}")
        plt.close()
        
    except ImportError:
        print("⚠ Matplotlib not available, skipping plots")
    
    print("\n" + "="*70)
    print("All files saved successfully!")
    print("="*70)
    
    return history


if __name__ == "__main__":
    train_model()