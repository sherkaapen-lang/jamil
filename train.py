import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms
import timm
import copy

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, x, target):
        logprobs = torch.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        return (self.confidence * nll_loss + self.smoothing * smooth_loss).mean()

def get_loaders():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = datasets.ImageFolder('./dataset/train', transform=train_transform)
    val_dataset = datasets.ImageFolder('./dataset/test', transform=val_transform)
    
    selected_classes = ['airport_inside', 'artstudio', 'auditorium', 'bakery', 'bar']
    train_sel_indices = [train_dataset.class_to_idx[cls] for cls in selected_classes]
    val_sel_indices = [val_dataset.class_to_idx[cls] for cls in selected_classes]
    
    train_idx = [i for i, (_, label) in enumerate(train_dataset.samples) if label in train_sel_indices]
    val_idx = [i for i, (_, label) in enumerate(val_dataset.samples) if label in val_sel_indices]
    
    train_map = {old: new for new, old in enumerate(train_sel_indices)}
    val_map = {old: new for new, old in enumerate(val_sel_indices)}
    
    class MappedSubset(torch.utils.data.Dataset):
        def __init__(self, subset, mapping):
            self.subset = subset
            self.mapping = mapping
        def __getitem__(self, index):
            img, target = self.subset[index]
            return img, self.mapping[target]
        def __len__(self):
            return len(self.subset)
            
    final_train = MappedSubset(Subset(train_dataset, train_idx), train_map)
    final_val = MappedSubset(Subset(val_dataset, val_idx), val_map)
    
    train_loader = DataLoader(final_train, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(final_val, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader, len(final_train), len(final_val)

def train(model_name='resnet34', epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, len_train, len_val = get_loaders()
    
    model = timm.create_model(model_name, pretrained=True, num_classes=5).to(device)
    criterion = LabelSmoothingCrossEntropy()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda' if torch.cuda.is_available() else 'cpu')
    
    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss, corrects = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda' if torch.cuda.is_available() else 'cpu'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            if torch.cuda.is_available():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)
            
        scheduler.step()
        
        # Validation
        model.eval()
        val_corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)
                
        val_acc = val_corrects.double().item() / len_val
        print(f"Epoch {epoch+1} - Train Loss: {running_loss/len_train:.4f} | Val Acc: {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_model_5.pth')
            
if __name__ == '__main__':
    train()
