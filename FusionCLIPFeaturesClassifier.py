import os
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import pandas as pd
import argparse
import random


class DementiaFusionDataset(Dataset):
    def __init__(self, spectrogram_root, csv_paths, processor, img_size=(224,224)):
        dfs = []
        for csv_path, label in csv_paths:
            df = pd.read_csv(csv_path)
            df['label'] = label
            df['id'] = df['filename'].str.replace('.mp3','')
            dfs.append(df)

        self.data = pd.concat(dfs, ignore_index=True)
        self.ids = self.data['id'].tolist()
        self.features = self.data.drop(columns=['filename','id','label']).values.astype(float)
        self.labels = self.data['label'].values.astype(int)

        self.spectrogram_root = spectrogram_root
        self.processor = processor
        self.img_size = img_size

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        sample_id = self.ids[idx]
        for cls in ['Control','Dementia']:
            path = os.path.join(self.spectrogram_root, cls, f"{sample_id}.png")
            if os.path.isfile(path):
                image = Image.open(path).convert('RGB').resize(self.img_size)
                break
        else:
            raise FileNotFoundError(f"Missing spectrogram for {sample_id}")
        inputs = self.processor(images=image, return_tensors='pt')
        pixels = inputs.pixel_values.squeeze(0)
        audio = torch.tensor(self.features[idx], dtype=torch.float)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return pixels, audio, label


class FusionClassifier(nn.Module):
    def __init__(self, clip_model, audio_dim, hidden=256, drop_prob=0.2):
        super().__init__()
        self.clip = clip_model
        for p in self.clip.parameters(): p.requires_grad=False
        emb_dim = clip_model.config.projection_dim
        self.head = nn.Sequential(
            nn.Linear(emb_dim + audio_dim, hidden),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden, 2)
        )

    def forward(self, pixels, audio):
        img_emb = self.clip.get_image_features(pixel_values=pixels)
        x = torch.cat([img_emb, audio], dim=1)
        return self.head(x)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for pixels, audios, labels in loader:
            pixels, audios, labels = pixels.to(device), audios.to(device), labels.to(device)
            preds = model(pixels, audios).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

def train_and_eval(args):
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    clip = CLIPModel.from_pretrained(args.clip_name).to(device)
    clip.eval()
    processor = CLIPProcessor.from_pretrained(args.clip_name)
    ds = DementiaFusionDataset(args.spectro_root,
                               [(args.control_csv,0),(args.dementia_csv,1)],
                               processor)
    indices = list(range(len(ds)))
    random.seed(args.seed)
    random.shuffle(indices)
    split = int(args.test_split * len(ds))
    test_idx = indices[:split]
    train_idx = indices[split:]
    train_loader = DataLoader(Subset(ds, train_idx), batch_size=args.batch_size, shuffle=True)
    test_loader  = DataLoader(Subset(ds, test_idx),  batch_size=args.batch_size)
    audio_dim = ds.features.shape[1]
    model = FusionClassifier(clip, audio_dim).to(device)
    optimizer = optim.Adam(model.head.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_test_acc = 0.0
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0.0
        for pixels, audios, labels in train_loader:
            pixels, audios, labels = pixels.to(device), audios.to(device), labels.to(device)
            logits = model(pixels, audios)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_acc = evaluate(model, train_loader, device)
        test_acc  = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{args.epochs} | Loss {total_loss/len(train_loader):.4f} | Train {train_acc:.4f} | Test {test_acc:.4f}")
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save({
                'clip_name': args.clip_name,
                'head_state': model.head.state_dict(),
                'audio_dim': audio_dim,
                'hidden': model.head[0].out_features,
                'indices': indices
            }, args.save_path)
    print(f"Best test acc {best_test_acc:.4f}, model saved to {args.save_path}")


def test_only(args):
    ckpt = torch.load(args.save_path, map_location='cpu')
    clip = CLIPModel.from_pretrained(ckpt['clip_name'])
    processor = CLIPProcessor.from_pretrained(ckpt['clip_name'])
    ds = DementiaFusionDataset(args.spectro_root,
                               [(args.control_csv,0),(args.dementia_csv,1)],
                               processor)
    indices = ckpt['indices']
    split = int(args.test_split * len(ds))
    test_idx = indices[:split]
    loader = DataLoader(Subset(ds, test_idx), batch_size=args.batch_size)
    model = FusionClassifier(clip, ckpt['audio_dim'], hidden=ckpt['hidden'])
    model.head.load_state_dict(ckpt['head_state'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    acc = evaluate(model, loader, device)
    print(f"Test Accuracy: {acc:.4f} on {len(test_idx)} samples")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spectro_root', default='./DementiaBank/spectrograms')
    parser.add_argument('--control_csv', default='./DementiaBank/features/audio/all_control_audio_features.csv')
    parser.add_argument('--dementia_csv', default='./DementiaBank/features/audio/all_dementia_audio_features.csv')
    parser.add_argument('--clip_name', default='openai/clip-vit-base-patch32')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--test_split', type=float, default=0.2)
    parser.add_argument('--save_path', default='fusion_model.pt')
    parser.add_argument('--mode', choices=['train','test'], default='train')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.mode == 'train':
        train_and_eval(args)
    else:
        test_only(args)
