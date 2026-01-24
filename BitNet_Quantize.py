class BitNetQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor) -> torch.Tensor:
        gamma = weight.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        weight_scaled = weight / gamma
        weight_quant = weight_scaled.round().clamp(-1, 1)
        return weight_quant * gamma
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output

