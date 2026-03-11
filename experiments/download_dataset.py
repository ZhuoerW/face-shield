import torchvision.datasets as datasets

# Download CelebA dataset to data/images
dataset = datasets.CelebA(root='data/images', download=True)
print("CelebA dataset downloaded successfully.")