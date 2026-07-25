
from xml.parsers.expat import model

import torch
import matplotlib.pyplot as plt
import torchvision.utils as vutils


from src.models.ddpm import diffusion_model


class ModelLoder():
    def __init__(self, model_name, model_class, model_path , config_class , DEVICE):
        self.model_name = model_name
        self.model_class = model_class
        self.model_path = model_path
        self.config_class = config_class
        self.DEVICE = DEVICE

        self.model = self.load_model()

    def load_model(self):
        device = torch.device(self.DEVICE)

        if self.model_name == "vae":
                model = self.model_class(base_ch=self.config_class.VAE_BASE_CH, latent_dim=self.config_class.VAE_LATENT).to(device)
                state_dict = torch.load(self.model_path, map_location=device)
                model.load_state_dict(state_dict)
                return model
        
        elif self.model_name == "ddpm":
                model = self.model_class(base_ch=self.config_class.BASE_CH, time_dim=256, ch_mults=(1,2,4)).to(device)
                state_dict = torch.load(self.model_path, map_location=device)
                model.load_state_dict(state_dict)
                
                return model
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")


    def generate_samples(self, num_samples):
        
        self.model.eval()

        if self.model_name == "vae":
            with torch.no_grad():
                samples = self.model.sample(num_samples, self.DEVICE)

            # Display samples
            grid = vutils.make_grid(samples.cpu(), nrow=8)
            plt.figure(figsize=(8,8)); plt.axis("off")
            plt.title(f"{self.model_class.__name__} Generated Samples (N={num_samples})")
            plt.imshow(grid.permute(1,2,0)); plt.show()

            return samples

        elif self.model_name == "ddpm":

            samples = diffusion_model.sample(self.model, (num_samples, 3, self.config_class.DDPM_IMG_SIZE, self.config_class.DDPM_IMG_SIZE), self.DEVICE)
            samples = (samples + 1) / 2   # back to [0,1] for display

            grid = vutils.make_grid(samples.cpu(), nrow=8)
            plt.figure(figsize=(8,8)); plt.axis("off")
            plt.title(f"{self.model_class.__name__} Generated Samples (N={num_samples})")
            plt.imshow(grid.permute(1,2,0)); plt.show()

            return samples

        


