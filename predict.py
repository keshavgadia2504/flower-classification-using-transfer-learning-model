import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys
import os
from pathlib import Path


class InceptionFlowerPredictor:
    """Inception v3 flower classification predictor"""
    
    def __init__(self, model_path='best_model.pth', class_names_path='class_names.txt'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print("="*70)
        print("🌸 Inception v3 Flower Classification Predictor")
        print("="*70)
        
        # Load class names
        self.class_names = self._load_class_names(class_names_path)
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Transform for Inception v3 (299x299)
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        print(f"Device: {self.device}")
        print("="*70)
        print()
    
    def _load_class_names(self, path):
        """Load class names from file"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Class names file not found: {path}")
        
        with open(path, 'r') as f:
            classes = [line.strip() for line in f.readlines()]
        
        print(f"✓ Loaded {len(classes)} classes: {', '.join(classes)}")
        return classes
    
    def _load_model(self, path):
        """Load Inception v3 model"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        print(f"✓ Loading model from: {path}")
        
        # Create model
        model = models.inception_v3(weights=None)
        num_classes = len(self.class_names)
        
        # Modify classifiers
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        # Load weights
        checkpoint = torch.load(path, map_location=self.device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'best_acc' in checkpoint:
                print(f"✓ Best training accuracy: {checkpoint['best_acc']:.4f}")
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        model.eval()
        
        print(f"✓ Model loaded successfully")
        return model
    
    def predict(self, image_path, top_k=5):
        """Predict flower class for an image"""
        # Check if file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load and preprocess image
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        except Exception as e:
            raise ValueError(f"Error loading image: {e}")
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            top_probs, top_indices = torch.topk(probs, min(top_k, len(self.class_names)))
        
        # Format results
        predictions = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            predictions.append({
                'class': self.class_names[idx.item()],
                'confidence': prob.item() * 100
            })
        
        return {
            'image': os.path.basename(image_path),
            'path': image_path,
            'predictions': predictions
        }


def print_results(results):
    """Print prediction results"""
    print("\n" + "="*70)
    print(f"📷 IMAGE: {results['image']}")
    print("="*70)
    
    if 'error' in results:
        print(f"❌ Error: {results['error']}")
    else:
        print(f"\n🌸 PREDICTION: {results['predictions'][0]['class']}")
        print(f"   Confidence: {results['predictions'][0]['confidence']:.2f}%")
        
        if len(results['predictions']) > 1:
            print(f"\nTop {len(results['predictions'])} Predictions:")
            print("-"*70)
            for i, pred in enumerate(results['predictions'], 1):
                bar = "█" * int(pred['confidence'] / 2)
                print(f"  {i}. {pred['class']:20s} {pred['confidence']:6.2f}% {bar}")
    
    print("="*70)


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [image_path2 ...] [options]")
        print("\nOptions:")
        print("  --model PATH        Model checkpoint path (default: best_model.pth)")
        print("  --classes PATH      Class names file path (default: class_names.txt)")
        print("  --top-k N           Show top N predictions (default: 5)")
        print("\nExamples:")
        print("  python predict.py flower.jpg")
        print("  python predict.py img1.jpg img2.jpg img3.jpg")
        print("  python predict.py flower.jpg --top-k 3")
        print('  python predict.py "path with spaces/flower.jpg"')
        sys.exit(1)
    
    # Parse arguments manually
    model_path = 'best_model.pth'
    class_names_path = 'class_names.txt'
    top_k = 5
    image_paths = []
    
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == '--model' and i + 1 < len(sys.argv):
            model_path = sys.argv[i + 1]
            i += 2
        elif arg == '--classes' and i + 1 < len(sys.argv):
            class_names_path = sys.argv[i + 1]
            i += 2
        elif arg == '--top-k' and i + 1 < len(sys.argv):
            top_k = int(sys.argv[i + 1])
            i += 2
        else:
            image_paths.append(arg)
            i += 1
    
    if not image_paths:
        print("❌ Error: No image paths provided")
        sys.exit(1)
    
    try:
        # Initialize predictor
        predictor = InceptionFlowerPredictor(model_path, class_names_path)
        
        # Process images
        for image_path in image_paths:
            try:
                results = predictor.predict(image_path, top_k)
                print_results(results)
            except Exception as e:
                print_results({
                    'image': os.path.basename(image_path),
                    'error': str(e)
                })
    
    except Exception as e:
        print(f"\n❌ Fatal Error: {e}")
        print(f"Error type: {type(e).__name__}")
        print(f"Error occurred at:")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()