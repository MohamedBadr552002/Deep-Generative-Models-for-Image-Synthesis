
import torch
import torch.nn as nn

from src.config.vae_config import VaeConfig

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 4, stride, 1)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class DeconvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2, activation=True):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_ch, out_ch, 4, stride, 1)
        self.norm = nn.BatchNorm2d(out_ch)
        self.activation = activation
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.deconv(x)
        return self.act(self.norm(x)) if self.activation else x


class Encoder(nn.Module):
    def __init__(self, img_channels=3, base_ch=32, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(img_channels, base_ch),        # 32x32
            ConvBlock(base_ch, base_ch * 2),          # 16x16
            ConvBlock(base_ch * 2, base_ch * 4),      # 8x8
            ConvBlock(base_ch * 4, base_ch * 8),      # 4x4
        )
        self.flatten_dim = base_ch * 8 * 4 * 4
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

    def forward(self, x):
        h = self.net(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

class Decoder(nn.Module):
    def __init__(self, img_channels=3, base_ch=32, latent_dim=128):
        super().__init__()
        self.base_ch = base_ch
        self.fc = nn.Linear(latent_dim, base_ch * 8 * 4 * 4)
        self.net = nn.Sequential(
            DeconvBlock(base_ch * 8, base_ch * 4),
            DeconvBlock(base_ch * 4, base_ch * 2),
            DeconvBlock(base_ch * 2, base_ch),
            DeconvBlock(base_ch, img_channels, activation=False),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self.base_ch * 8, 4, 4)
        return torch.sigmoid(self.net(h))



class VAE(nn.Module):
    def __init__(self, img_channels=3, base_ch=32, latent_dim=128):
        super().__init__()
        self.encoder = Encoder(img_channels, base_ch, latent_dim)
        self.decoder = Decoder(img_channels, base_ch, latent_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def sample(self, n, device):
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z)


