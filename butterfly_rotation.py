class ButterflyRotation(nn.Module):
    def __init__(self, dim: int, num_layers: int = None):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers or max(int(math.log2(dim)), 4)
        self.angles = nn.ParameterList([
            nn.Parameter(torch.randn(dim // 2) * 0.02)
            for _ in range(self.num_layers)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        if x.dim() == 2:
            x = x.unsqueeze(1)
        batch, seq_len, dim = x.shape
        for layer_idx in range(self.num_layers):
            stride = 2 ** (layer_idx + 1)
            x = self._apply_butterfly_layer(x, self.angles[layer_idx], stride)
        if len(original_shape) == 2:
            x = x.squeeze(1)
        return x
    
    def _apply_butterfly_layer(self, x: torch.Tensor, angles: torch.Tensor, stride: int) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        x_reshaped = x.reshape(batch, seq_len, dim // stride, stride)
        half_stride = stride // 2
        num_groups = dim // stride
        cos_angles = torch.cos(angles[:dim // 2]).reshape(num_groups, half_stride)
        sin_angles = torch.sin(angles[:dim // 2]).reshape(num_groups, half_stride)
        x1 = x_reshaped[..., :half_stride]
        x2 = x_reshaped[..., half_stride:]
        y1 = cos_angles * x1 - sin_angles * x2
        y2 = sin_angles * x1 + cos_angles * x2
        y = torch.cat([y1, y2], dim=-1)
        return y.reshape(batch, seq_len, dim)
