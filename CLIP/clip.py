import torch
import torch.nn as nn 
from torch.nn import functional as F
import math
import torchvision.models as models 
from dataset import get_loaders
from transformers import GPT2Config, GPT2Model
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


N_EMB_CONTRASTIVE = 256
EMB_TEXT = 768
EMB_IMG = 512  # resnet18 with fc=Identity outputs 512
N_EPOCHS = 10

class CLIP(nn.Module):
    def __init__(self, text_encoder:nn.Module, img_encoder:nn.Module,n_emb_t:int,n_emb_i:int):
        super().__init__()

        self.text_encoder = text_encoder
        self.img_encoder = img_encoder
        self.n_emb_t =n_emb_t
        self.n_emb_i = n_emb_i

        self.text_embedding = nn.Linear(n_emb_t,N_EMB_CONTRASTIVE)
        self.img_embedding = nn.Linear(n_emb_i,N_EMB_CONTRASTIVE)
        self.t = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def forward(self,x_img,x_text):
        #embedding for each encoder
        x_img = x_img.to(DEVICE)
        x_text = x_text.to(DEVICE)
        I_f = self.img_encoder(x_img)
        T_f = self.text_encoder(x_text) 
        T_f = T_f.last_hidden_state.mean(dim=1)

        I_e = F.normalize(self.img_embedding(I_f),dim=1)
        T_e = F.normalize(self.text_embedding(T_f),dim=1)
        
        self.t.data = torch.clamp(self.t.data, 0, math.log(100))
        logits = I_e @ T_e.T * torch.exp(self.t)

        return logits 
    
def train(train_loader,model:nn.Module,optimizer,criterion):
    model.train()
    total_loss = 0.0
    for x_i, x_t in tqdm(train_loader, leave=False):

        x_i, x_t = x_i.to(DEVICE), x_t.to(DEVICE)
        labels = torch.arange(x_i.shape[0]).to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_i,x_t)
        loss_i = criterion(logits, labels)
        loss_t = criterion(logits.T,labels)
        loss = (loss_i + loss_t)/2
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def main():
    train_loader, val_loader = get_loaders()

    image_encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in image_encoder.parameters():
        param.requires_grad = False
    image_encoder.fc = nn.Identity()
    image_encoder = image_encoder.to(DEVICE)

    config = GPT2Config.from_pretrained('gpt2')
    text_encoder = GPT2Model(config)
    for param in text_encoder.parameters():
        param.requires_grad = False
    text_encoder = text_encoder.to(DEVICE)

    model = CLIP(text_encoder, image_encoder, EMB_TEXT, EMB_IMG).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(N_EPOCHS):
        loss = train(train_loader, model, optimizer, criterion)
        print(f"epoch {epoch+1}/{N_EPOCHS} | loss {loss:.4f}")

if __name__ == '__main__':
    main()