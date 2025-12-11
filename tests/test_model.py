import torch
from my_project.model import LitAutoEncoder

def test_model_output_shape():
    """モデルの出力形状が期待通りかテストする"""
    model = LitAutoEncoder()
    input_tensor = torch.randn(1, 28 * 28) # バッチサイズ1, 784次元
    
    # エンコーダーの出力テスト
    embedding = model(input_tensor)
    assert embedding.shape == (1, 3) # デフォルトのdecoder_hidden_dim=3

    # デコーダーを通した再構成のテスト
    # note: LitAutoEncoderのtraining_step内でdecoderが呼ばれているため、
    # ここでは手動でdecoderの形状も確認
    reconstructed = model.decoder(embedding)
    assert reconstructed.shape == (1, 28 * 28)