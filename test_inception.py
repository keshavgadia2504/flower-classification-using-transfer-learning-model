from torchvision import models

model = models.inception_v3(init_weights=True)
print("Model loaded successfully")