import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import os
from PIL import Image

# ==========================================
# 1. Configuration & Function Definitions
# ==========================================
DATA_DIR = '.'  
BATCH_SIZE = 32
IMG_SIZE = 224 

def train_optimized_model(model, train_loader, val_loader, optimizer, criterion, epochs, device):
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    
    best_val_loss = float('inf')
    patience_limit = 3
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                batch_loss = criterion(outputs, labels)
                
                val_loss += batch_loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {epoch_val_acc:.4f} | Val Loss: {epoch_val_loss:.4f}")
        
        scheduler.step(epoch_val_loss)
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0 
            torch.save(model.state_dict(), 'best_model.pth')
            print("  -> New best model found! Weights saved.")
        else:
            patience_counter += 1
            print(f"  -> No improvement. Early stopping patience: {patience_counter}/{patience_limit}")
            
        if patience_counter >= patience_limit:
            print(f"\n[!] Early stopping triggered! Restoring best weights.")
            model.load_state_dict(torch.load('best_model.pth', weights_only=True))
            break
    # This guarantees the best weights are loaded before the function ends
        model.load_state_dict(torch.load('best_model.pth', weights_only=True))
    print("Loading the best weights for final evaluation...") 
        

# ==========================================
# 2. Main Execution Block
# ==========================================
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 1. Loading the training folder TWICE to handle transforms correctly
    full_train_ds = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'training_set'), transform=train_transforms)
    full_val_ds = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'training_set'), transform=val_transforms)

    class_names = full_train_ds.classes

    # 2. Calculating the 85-15 Split for Train and Val sets
    total_size = len(full_train_ds)
    train_size = int(0.85 * total_size)
    val_size = total_size - train_size

    # 3. Create fixed random indices to securely lock in the split
    generator = torch.Generator().manual_seed(42) 
    indices = torch.randperm(total_size, generator=generator).tolist()

    # 4. Building the Subsets
    train_dataset = Subset(full_train_ds, indices[:train_size])
    val_dataset = Subset(full_val_ds, indices[train_size:])
    
    # 5. Keeping the Test Set completely locked away
    test_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, 'test_set'), transform=val_transforms)

    # 6. Build the DataLoaders 
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Importing ResNet50
    print("Loading ResNet50 and building custom head...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Freezing base model
    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(2048, 256),
        nn.ReLU(),
        nn.Dropout(p=0.4),
        nn.Linear(256, len(class_names)) 
    )

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Phase 1: Training Custom Classification Head ---")
    optimizer_phase1 = optim.Adam(model.fc.parameters(), lr=0.001)
    train_optimized_model(model, train_loader, val_loader, optimizer_phase1, criterion, epochs=2, device=device)

    print("\n--- Phase 2: Fine-Tuning Entire Model ---")
    for param in model.parameters():
        param.requires_grad = True

    optimizer_phase2 = optim.Adam(model.parameters(), lr=1e-5)
    train_optimized_model(model, train_loader, val_loader, optimizer_phase2, criterion, epochs=10, device=device)

    print("\n--- Final Evaluation ---")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(all_labels, all_preds))

    def test_unseen_image(image_path, model, device, class_names):
        try:
            model.eval()
            image = Image.open(image_path).convert('RGB')
            input_tensor = val_transforms(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                
            top_prob, top_class_idx = torch.max(probabilities, 0)
            predicted_class = class_names[top_class_idx]
            print(f"\nPrediction for {image_path}: {predicted_class} (Confidence: {top_prob.item()*100:.2f}%)")
        except Exception as e:
            print(f"Could not process image {image_path}. Error: {e}")

    #Testing with Unknown Image
    test_unseen_image(r'C:\Users\tanth\OneDrive\Desktop\Documents\ML\DATABYTE\Task 1\CV\dog.jpeg', model, device, class_names)