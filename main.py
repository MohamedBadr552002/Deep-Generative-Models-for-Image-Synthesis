
from pathlib import Path
import math

import streamlit as st
import torch

from src.config.ddpm_config import ddpm_config
from src.config.vae_config import vae_config
from src.model_loder import ModelLoder
from src.models.ddpm import UNet, diffusion_model
from src.models.vae import VAE


BASE_DIR = Path(__file__).resolve().parent

MODEL_OPTIONS = {
    "emoji": {
        "vae": {
            "path": BASE_DIR / "models" / "vae_emoji.pt",
            "class": VAE,
            "config": vae_config,
        },
        "ddpm": {
            "path": BASE_DIR / "models" / "ddpm_unet_emoji.pt",
            "class": UNet,
            "config": ddpm_config,
        },
    },
    "anime": {
        "vae": {
            "path": BASE_DIR / "models" / "vae_anime.pt",
            "class": VAE,
            "config": vae_config,
        },
        "ddpm": {
            "path": BASE_DIR / "models" / "ddpm_unet_anime.pt",
            "class": UNet,
            "config": ddpm_config,
        },
    },
}


def build_grid(samples: torch.Tensor, nrow: int) -> torch.Tensor:
    samples = samples.detach().cpu()
    count, channels, height, width = samples.shape
    columns = min(nrow, count)
    rows = math.ceil(count / columns)
    grid = torch.ones(channels, rows * height, columns * width)

    for index, image in enumerate(samples):
        row = index // columns
        col = index % columns
        top = row * height
        left = col * width
        grid[:, top : top + height, left : left + width] = image

    return grid


@st.cache_resource
def load_model(model_name: str, category: str, device: str):
    model_info = MODEL_OPTIONS[category][model_name]
    return ModelLoder(
        model_name=model_name,
        model_class=model_info["class"],
        model_path=str(model_info["path"]),
        config_class=model_info["config"],
        DEVICE=device,
    )


def generate_samples(loader: ModelLoder, num_samples: int) -> torch.Tensor:
    loader.model.eval()

    if loader.model_name == "vae":
        with torch.no_grad():
            return loader.model.sample(num_samples, loader.DEVICE)

    if loader.model_name == "ddpm":
        with torch.no_grad():
            samples = diffusion_model.sample(
                loader.model,
                (num_samples, 3, loader.config_class.DDPM_IMG_SIZE, loader.config_class.DDPM_IMG_SIZE),
                loader.DEVICE,
            )
        return (samples + 1) / 2

    raise ValueError(f"Unsupported model: {loader.model_name}")


def main() -> None:
    st.set_page_config(page_title="VAE vs DDPM Sample Generator", layout="wide")
    st.title("VAE vs DDPM Sample Generator")
    st.write("Select a dataset category and inference model to generate samples from the saved checkpoints.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.caption(f"Using device: {device}")

    col1, col2, col3 = st.columns(3)
    with col1:
        category = st.selectbox("Sample category", options=list(MODEL_OPTIONS.keys()), index=0)
    with col2:
        model_name = st.selectbox("Inference model", options=["vae", "ddpm"], index=0)
    with col3:
        num_samples = st.slider("Number of samples", min_value=1, max_value=64, value=16, step=1)

    if st.button("Generate samples", type="primary"):
        loader = load_model(model_name, category, device)
        samples = generate_samples(loader, num_samples)
        grid = build_grid(samples, nrow=min(8, num_samples))

        st.subheader(f"{category.upper()} · {model_name.upper()}")
        st.image(grid.permute(1, 2, 0).numpy(), clamp=True)


if __name__ == "__main__":
    main()