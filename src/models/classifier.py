import torch
import torch.nn as nn
from torchvision import models


class ReceiptClassifier(nn.Module):
    """
    Binary classifier for receipt detection using EfficientNet-B0.
    
    Uses transfer learning with a pretrained EfficientNet-B0 backbone
    and a custom classification head.
    """
    
    def __init__(self, num_classes=2, dropout_rate=0.3):
        super(ReceiptClassifier, self).__init__()
        
        # Load pretrained EfficientNet-B0
        self.backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
        
        # Get the number of features from the last layer
        num_features = self.backbone.classifier[1].in_features
        
        # Replace classifier head with custom layers
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)
    
    def freeze_backbone(self):
        """Freeze the backbone layers for transfer learning."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all layers for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


def get_model(num_classes=2, freeze_backbone=True):
    """
    Factory function to create and initialize the model.
    
    Args:
        num_classes: Number of output classes (default: 2 for binary)
        freeze_backbone: Whether to freeze pretrained layers initially
        
    Returns:
        Initialized ReceiptClassifier model
    """
    model = ReceiptClassifier(num_classes=num_classes)
    
    if freeze_backbone:
        model.freeze_backbone()
        
    return model
