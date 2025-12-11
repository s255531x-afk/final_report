import torch
import lightning as L
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision import transforms
from my_project.model import LitAutoEncoder

def main():
    # 再現性の確保: シードの固定
    L.seed_everything(42)

    # データセットの準備
    dataset = MNIST(root="./data", download=True, transform=transforms.ToTensor())
    train_set, val_set = random_split(dataset, [55000, 5000])

    train_loader = DataLoader(train_set, batch_size=32, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=32, num_workers=2)

    # モデルの初期化
    model = LitAutoEncoder(encoder_hidden_dim=64, decoder_hidden_dim=3)

    # トレーナーの設定
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="auto",
        devices="auto",
        default_root_dir="experiments" # ログの保存先を指定
    )

    # 学習実行
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)

if __name__ == "__main__":
    main()