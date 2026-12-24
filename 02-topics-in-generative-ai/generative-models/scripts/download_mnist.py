from torchvision import datasets, transforms

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform,
)

print("Number of samples:", len(train_dataset))
print("Image shape:", train_dataset[0][0].shape)
print("Label:", train_dataset[0][1])