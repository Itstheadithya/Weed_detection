import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models
import torch.nn as nn
import cv2
import numpy as np
from django.conf import settings

# Define class labels
class_names = ["BlackGrass", "Charlock", "Cleavers", "Maize"]

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model file mapping
MODEL_FILES = {
    "resnet": "ResNet50_best.pth",
    "efficientnet": "EfficientNet-B0_best.pth"
}

# Function to load model based on selection
def load_model(model_type="resnet"):
    model_filename = MODEL_FILES.get(model_type)
    
    if not model_filename:
        raise ValueError("Invalid model type. Choose 'resnet' or 'efficientnet'.")

    model_path = os.path.join(settings.BASE_DIR, model_filename)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights file not found at {model_path}")
    
    if model_type == "resnet":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
    elif model_type == "efficientnet":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    print(f"{model_type} model loaded successfully.")
    return model

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Single plant detection function
def detect_plant(image_path, output_path, model_type="resnet", threshold=0.85):
    model = load_model(model_type)  # Load the selected model

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Image could not be read. Check the image path.")

    # Convert to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width, _ = image.shape

    # Process entire image as a single entity
    image_pil = Image.fromarray(image)
    input_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    binary_label = "Not-Weed" if predicted_class == "Maize" else "Weed"

    # Draw bounding box covering the entire image
    box_color = (0, 255, 0) if binary_label == "Not-Weed" else (255, 0, 0)
    box_margin = int(min(width, height) * 0.2)
    cv2.rectangle(image, (box_margin, box_margin), (width - box_margin, height - box_margin), box_color, 3)
    text = f"{binary_label} ({confidence_score:.2f})"
    cv2.putText(image, text, (box_margin + 10, box_margin + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

    # Convert image to BGR for saving
    output_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, output_image)

    return output_path, [(0, 0, binary_label, confidence_score)]
