import torch
from torch import nn
import torch.nn.functional as F
import lightning as L

class LitAutoEncoder(L.LightningModule):
    def __init__(self, encoder_hidden_dim: int = 64, decoder_hidden_dim: int = 3) -> None:
        super().__init__()
        # ハイパーパラメータを保存
        self.save_hyperparameters()
        
        # モデル定義
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(encoder_hidden_dim, decoder_hidden_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(decoder_hidden_dim, encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(encoder_hidden_dim, 28 * 28)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.encoder(x)
        return embedding

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, _ = batch
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        loss = F.mse_loss(x_hat, x)
        
        # ログの記録
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch: list[torch.Tensor], batch_idx: int) -> None:
        x, _ = batch
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        loss = F.mse_loss(x_hat, x)
        
        # 検証データのロスを記録
        self.log("val_loss", loss)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer