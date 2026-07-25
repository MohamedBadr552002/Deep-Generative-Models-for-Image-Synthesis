import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config.ddpm_config import ddpm_config


class SinusoidalTimeEmbedding(nn.Module):
    """
    This class generates a sinusoidal positional embedding for a given time step t.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2: emb = F.pad(emb, (0, 1))
        return emb

class TimeMLP(nn.Module):
    """
    This class takes the sinusoidal time embedding and processes it
    further through a small Multi-Layer Perceptron (MLP)
    """
    def __init__(self, dim, out_dim):
        super().__init__()
        self.embed = SinusoidalTimeEmbedding(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))
    def forward(self, t):
        return self.mlp(self.embed(t))




class ResidualBlock(nn.Module):
    """
    This class defines a residual block that takes an input tensor and a time embedding, processes them through two convolutional layers with group normalization and activation functions, and adds a skip connection to the output.
    """
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()
    def forward(self, x, t_emb):
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)

class SelfAttention(nn.Module):
    """
    This block allows the model to weigh the importance of different parts
    of the input feature map relative to each other.
    """
    def __init__(self, ch, n_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.mha = nn.MultiheadAttention(ch, n_heads, batch_first=True)
    def forward(self, x):
        b, c, h, w = x.shape
        h_ = self.norm(x).reshape(b, c, h*w).permute(0, 2, 1)
        attn_out, _ = self.mha(h_, h_, h_)
        return x + attn_out.permute(0, 2, 1).reshape(b, c, h, w)


class Down(nn.Module):
    def __init__(self, ch): super().__init__(); self.op = nn.Conv2d(ch, ch, 4, 2, 1)
    def forward(self, x): return self.op(x)

class Up(nn.Module):
    def __init__(self, ch): super().__init__(); self.op = nn.ConvTranspose2d(ch, ch, 4, 2, 1)
    def forward(self, x): return self.op(x)




class UNet(nn.Module):
    """
    This class defines a U-Net architecture for image generation tasks.
    """
    def __init__(self, img_channels=3, base_ch=64, time_dim=256, ch_mults=(1,2,4)):
        super().__init__()
        self.time_mlp = TimeMLP(base_ch, time_dim)
        self.in_conv = nn.Conv2d(img_channels, base_ch, 3, padding=1)
        chs = [base_ch * m for m in ch_mults]
        self.down_blocks, self.downsamples = nn.ModuleList(), nn.ModuleList()
        in_ch = base_ch
        for out_ch in chs:
            self.down_blocks.append(ResidualBlock(in_ch, out_ch, time_dim))
            self.downsamples.append(Down(out_ch))
            in_ch = out_ch
        self.mid_block1 = ResidualBlock(in_ch, in_ch, time_dim)
        self.mid_attn = SelfAttention(in_ch)
        self.mid_block2 = ResidualBlock(in_ch, in_ch, time_dim)
        self.up_blocks, self.upsamples = nn.ModuleList(), nn.ModuleList()
        for out_ch in reversed(chs):
            self.upsamples.append(Up(in_ch))
            self.up_blocks.append(ResidualBlock(in_ch + out_ch, out_ch, time_dim))
            in_ch = out_ch
        self.out_norm = nn.GroupNorm(8, in_ch)
        self.out_conv = nn.Conv2d(in_ch, img_channels, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = self.in_conv(x)
        skips = []
        for block, down in zip(self.down_blocks, self.downsamples):
            h = block(h, t_emb); skips.append(h); h = down(h)
        h = self.mid_block1(h, t_emb); h = self.mid_attn(h); h = self.mid_block2(h, t_emb)
        for up, block in zip(self.upsamples, self.up_blocks):
            h = up(h)
            h = torch.cat([h, skips.pop()], dim=1)
            h = block(h, t_emb)
        return self.out_conv(self.act(self.out_norm(h)))


class GaussianDiffusion:
    """
    This class implements the Gaussian Diffusion process, which is a key component of Denoising Diffusion Probabilistic Models (DDPMs). It defines the forward and reverse diffusion processes, including sampling and training loss computation.
    """
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = timesteps
        self.device = device
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = F.pad(self.alpha_bars[:-1], (1, 0), value=1.0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)
        self.posterior_variance = self.betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars)

    def q_sample(self, x0, t, noise=None):
        if noise is None: noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alpha_bars[t][:, None, None, None]
        sqrt_omab = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]
        return sqrt_ab * x0 + sqrt_omab * noise, noise

    def training_loss(self, model, x0):
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), device=x0.device).long()
        x_t, noise = self.q_sample(x0, t)
        pred_noise = model(x_t, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def p_sample(self, model, x_t, t_index):
        t = torch.full((x_t.size(0),), t_index, device=x_t.device, dtype=torch.long)
        beta_t = self.betas[t_index]
        sqrt_omab_t = self.sqrt_one_minus_alpha_bars[t_index]
        sqrt_recip_alpha_t = 1.0 / torch.sqrt(self.alphas[t_index])
        pred_noise = model(x_t, t)
        mean = sqrt_recip_alpha_t * (x_t - beta_t / sqrt_omab_t * pred_noise)
        if t_index == 0: return mean
        noise = torch.randn_like(x_t)
        var = self.posterior_variance[t_index]
        return mean + torch.sqrt(var) * noise

    @torch.no_grad()
    def sample(self, model, shape, device):
        x = torch.randn(shape, device=device)
        for t_index in reversed(range(self.T)):
            x = self.p_sample(model, x, t_index)
        return x.clamp(-1, 1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
diffusion_model = GaussianDiffusion(timesteps=ddpm_config.T_STEPS, device=device)