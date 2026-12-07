import re
import sys
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torchvision import transforms

from lab2_train import SimpleNet


transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])


def prepare_mnist_image(image_path: Path) -> torch.Tensor:
    """Конвертує PNG у чорно-білий тензор формату MNIST."""
    img = Image.open(image_path)
    img = img.convert('L')
    img = ImageOps.invert(img)
    img_tensor = transform(img).unsqueeze(0)
    if img_tensor.shape != (1, 1, 28, 28):
        raise RuntimeError(f"Неправильна розмірність тензора: {tuple(img_tensor.shape)}")
    return img_tensor


def expected_label(image_path: Path):
    match = re.search(r"(?:digit[_\- ]?|)(\d)", image_path.stem, re.IGNORECASE)
    return int(match.group(1)) if match else None


def print_table(rows):
    headers = ["№", "Файл", "Справжній", "Передбачення", "Впевненість", "Результат"]
    table_rows = []
    for number, row in enumerate(rows, start=1):
        table_rows.append([
            str(number),
            row["file"],
            str(row["expected"]),
            str(row["predicted"]),
            f"{row['confidence']:.2f}%",
            "Помилка",
        ])

    widths = [len(header) for header in headers]
    for row in table_rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    def format_row(row):
        return "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"

    print(separator)
    print(format_row(headers))
    print(separator)
    for row in table_rows:
        print(format_row(row))
    print(separator)


def main():
    base_dir = Path(__file__).resolve().parent
    digits_dir = base_dir / "Digits_data"
    model_path = base_dir / "mnist_model.pth"

    if not digits_dir.exists():
        print(f"Папку не знайдено: {digits_dir}")
        sys.exit(1)

    if not model_path.exists():
        print(f"Модель не знайдено: {model_path}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleNet().to(device)

    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)

    model.load_state_dict(state_dict)
    model.eval()

    image_paths = sorted(
        (path for path in digits_dir.glob("*.png") if expected_label(path) is not None),
        key=lambda path: expected_label(path),
    )

    if not image_paths:
        print("У папці Digits_data немає PNG-файлів з номером у назві.")
        sys.exit(0)

    total = 0
    correct = 0
    errors = []

    with torch.no_grad():
        for image_path in image_paths:
            expected = expected_label(image_path)
            image_tensor = prepare_mnist_image(image_path).to(device)
            probabilities = torch.softmax(model(image_tensor), dim=1)[0]
            predicted = int(probabilities.argmax().item())
            confidence = float(probabilities[predicted].item()) * 100

            total += 1
            if predicted == expected:
                correct += 1
            else:
                errors.append({
                    "file": image_path.name,
                    "expected": expected,
                    "predicted": predicted,
                    "confidence": confidence,
                })

    accuracy = 100 * correct / total
    print(f"Перевірено зображень: {total}")
    print(f"Правильно: {correct}")
    print(f"Помилок: {len(errors)}")
    print(f"Точність: {accuracy:.2f}%")

    if errors:
        print("\nКартинки, на яких модель помилилася:")
        print_table(errors)
    else:
        print("\nМодель не помилилася ні на одному зображенні.")


if __name__ == "__main__":
    main()
