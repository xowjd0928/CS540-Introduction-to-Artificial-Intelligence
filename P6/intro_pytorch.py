import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# Define class names for predict_label output
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot']

def get_data_loader(training=True):
    """
    Retrieves DataLoader for training or test set.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.FashionMNIST('./data', train=training, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=training)
    return loader

def build_model():
    """
    Builds and returns an untrained neural network model.
    """
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )
    return model

def train_model(model, train_loader, criterion, T):
    """
    Trains the model with the specified parameters.
    """
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    model.train()
    for epoch in range(T):
        correct = 0
        total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Calculate accuracy
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item() * labels.size(0)
        
        accuracy = 100 * correct / len(train_loader.dataset)
        avg_loss = total_loss / len(train_loader.dataset)
        print(f"Train Epoch: {epoch} Accuracy: {correct}/{len(train_loader.dataset)}({accuracy:.2f}%) Loss: {avg_loss:.3f}")

def evaluate_model(model, test_loader, criterion, show_loss=True):
    """
    Evaluates the trained model on the test set.
    """
    model.eval()
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item() * labels.size(0)

    accuracy = 100 * correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader.dataset)
    if show_loss:
        print(f"Average loss: {avg_loss:.4f}")
    print(f"Accuracy: {accuracy:.2f}%")

def predict_label(model, test_images, index):
    """
    Predicts the label for a single image and shows the top 3 predictions.
    """
    model.eval()
    with torch.no_grad():
        logits = model(test_images[index].unsqueeze(0))
        probabilities = F.softmax(logits, dim=1)[0]
        top3_prob, top3_idx = probabilities.topk(3)
        
        for i in range(3):
            label = class_names[top3_idx[i].item()]
            prob = top3_prob[i].item() * 100
            print(f"{label}: {prob:.2f}%")

# Example usage (for testing purposes)
if __name__ == '__main__':
    criterion = nn.CrossEntropyLoss()
    train_loader = get_data_loader()
    test_loader = get_data_loader(False)
    
    model = build_model()
    train_model(model, train_loader, criterion, 5)
    evaluate_model(model, test_loader, criterion, show_loss=True)
    
    test_images, _ = next(iter(test_loader))
    predict_label(model, test_images, 1)
