import torch

from lab1_data import get_data_loaders
from lab2_train import SimpleNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = get_data_loaders()

    model = SimpleNet().to(device)
    model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Точність моделі на тестових даних: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
