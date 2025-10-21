# scripts/retrain.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, ConcatDataset
import os
import json
from datetime import datetime
import shutil

def retrain_model():
    print("🔄 Iniciando re-entrenamiento con datos nuevos...")
    
    # Configuración
    DATA_PATH = './data/current'
    NEW_DATA_PATH = './data/new_data'
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Verificar si hay datos nuevos
    if not os.path.exists(NEW_DATA_PATH) or not os.listdir(NEW_DATA_PATH):
        print("ℹ️ No hay datos nuevos para re-entrenar")
        return False
    
    print(f"📊 Datos nuevos encontrados en: {NEW_DATA_PATH}")
    
    # Transformaciones (igual que tu entrenamiento original)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    try:
        # Cargar dataset actual + datos nuevos
        current_dataset = datasets.ImageFolder(DATA_PATH, transform=transform)
        new_dataset = datasets.ImageFolder(NEW_DATA_PATH, transform=transform)
        
        # Combinar datasets
        combined_dataset = ConcatDataset([current_dataset, new_dataset])
        
        # Verificar que las clases coinciden
        if current_dataset.classes != new_dataset.classes:
            print("❌ Las clases de los nuevos datos no coinciden")
            return False
            
        train_loader = DataLoader(combined_dataset, batch_size=32, shuffle=True)
        
        # Cargar modelo actual y continuar entrenamiento
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, len(current_dataset.classes))
        
        # Cargar pesos del modelo actual
        model.load_state_dict(torch.load('best_model.pth', map_location=DEVICE))
        model = model.to(DEVICE)
        
        # Fine-tuning con learning rate más bajo
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.00001)  # LR muy bajo para fine-tuning
        
        # Entrenamiento corto para fine-tuning
        model.train()
        for epoch in range(5):  # Solo 5 épocas para fine-tuning
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            
            print(f'Fine-tuning Epoch {epoch+1}/5, Loss: {running_loss/len(train_loader):.4f}')
        
        # Guardar nuevo modelo
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_model_path = f'best_model_retrained_{timestamp}.pth'
        torch.save(model.state_dict(), new_model_path)
        
        # Guardar modelo como el actual
        shutil.copy(new_model_path, 'best_model.pth')
        
        # Mover datos nuevos a la carpeta actual
        for class_name in os.listdir(NEW_DATA_PATH):
            src_dir = os.path.join(NEW_DATA_PATH, class_name)
            dst_dir = os.path.join(DATA_PATH, class_name)
            
            if not os.path.exists(dst_dir):
                os.makedirs(dst_dir)
                
            for img_file in os.listdir(src_dir):
                src_file = os.path.join(src_dir, img_file)
                dst_file = os.path.join(dst_dir, img_file)
                shutil.move(src_file, dst_file)
        
        # Limpiar carpeta de nuevos datos
        shutil.rmtree(NEW_DATA_PATH)
        os.makedirs(NEW_DATA_PATH)
        
        # Guardar métricas
        metrics = {
            'retrain_timestamp': datetime.now().isoformat(),
            'new_data_samples': len(new_dataset),
            'total_samples_after': len(combined_dataset),
            'classes': current_dataset.classes
        }
        
        with open('retrain_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"✅ Re-entrenamiento completado. Modelo actualizado: {new_model_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error en re-entrenamiento: {e}")
        return False

if __name__ == '__main__':
    retrain_model()