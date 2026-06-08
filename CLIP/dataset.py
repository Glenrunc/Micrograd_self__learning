import random
import os
import csv
from collections import defaultdict

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import GPT2Tokenizer
from PIL import Image


IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

IMG_DIR      = "data/flickr8k/Images"
CAPTIONS_FILE = "data/flickr8k/captions.txt"


def load_flickr8k(captions_file: str, val_split: float = 0.1):
    # captions.txt format: image,caption (header on first line)
    data = defaultdict(list)
    with open(captions_file, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            img_name, caption = row[0], row[1]
            data[img_name].append(caption)

    images = list(data.keys())
    random.shuffle(images)

    split = int(len(images) * (1 - val_split))
    train_images = images[:split]
    val_images   = images[split:]

    train_pairs = [(img, cap) for img in train_images for cap in data[img]]
    val_pairs   = [(img, cap) for img in val_images   for cap in data[img]]

    return train_pairs, val_pairs


class Flickr8kDataset(Dataset):
    def __init__(self, pairs: list, img_dir: str, max_length: int = 77):
        self.pairs    = pairs
        self.img_dir  = img_dir
        self.max_length = max_length

        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, caption = self.pairs[idx]

        image = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        image = self.transform(image)

        tokens = self.tokenizer(
            caption,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return image, tokens["input_ids"].squeeze(0)


def get_loaders(batch_size: int = 256, num_workers: int = 4, val_split: float = 0.1):
    train_pairs, val_pairs = load_flickr8k(CAPTIONS_FILE, val_split)

    train_loader = DataLoader(
        Flickr8kDataset(train_pairs, IMG_DIR),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        Flickr8kDataset(val_pairs, IMG_DIR),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
