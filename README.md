# VAE vs DDPM Emoji / Anime Generator

This project compares two generative models trained from scratch in PyTorch:

- Variational Autoencoder (VAE)
- Denoising Diffusion Probabilistic Model (DDPM)

The repository includes two notebook-based experiments, one for an emoji/cartoon dataset and one for an anime faces dataset, plus a Streamlit app for interactive inference from the saved checkpoints.

## Repository Layout

- `notebooks/VAE_vs_DDPM_Emoji_dataset.ipynb` - end-to-end emoji/cartoon experiment
- `notebooks/VAE_vs_DDPM_Anime_dataset.ipynb` - end-to-end anime experiment
- `main.py` - Streamlit app to generate samples from the saved VAE or DDPM checkpoints
- `models/` - saved weights for both datasets and both model families
- `docs` - Project Report

## What The Notebooks Do

Both notebooks follow the same workflow:

1. Install dependencies.
2. Download the dataset with `kagglehub`.
3. Clean and resize the images to `64x64` RGB samples.
4. Train a VAE from scratch.
5. Train a DDPM from scratch.
6. Generate qualitative sample grids.
7. Evaluate with FID and Inception Score.

The emoji notebook uses the Cartoon Faces / Cartoon Set dataset, and the anime notebook uses the Anime Face Dataset.

## Environment Setup




## Reproducing The Notebook Results


1.  Open one of the notebooks and run the cells from top to bottom.

2.  ensuring dependencies installation

- `torchmetrics[image]`
- `pytorch-fid`
- `scipy`
- `kagglehub`

3.  The notebook:

- put your own dataset URL in kaggle downloader
- Watch your dataset distribution and choose your samples 
- Run dataset Pipline for cleaned `64x64` RGB dataset
- Edit Configuration class for both models with your chosen training parameters 

```py
class VaeConfig():

  # TRAINING PRAMETERS
  VAE_IMG_SIZE = 64
  VAE_BATCH = 512
  VAE_EPOCHS = 50          # increase for higher fidelity
  VAE_LATENT = 128
  VAE_BETA = 0.5            # beta-VAE weighting on the KL term
  VAE_LR = 2e-3
  VAE_BASE_CH = 32


class DDPMConfig():
  DDPM_IMG_SIZE = 64
  DDPM_BATCH = 256
  DDPM_EPOCHS = 50
  T_STEPS = 1000
  BASE_CH = 64

```
- trains and evaluates the VAE and DDPM 
- Monitor training Curves (retrain if not accurate)
- saves or previews generated samples during the experiment


## Inference With Streamlit


1.  Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```


2.  The `main.py` entry point provides a small Streamlit UI for sampling from the saved checkpoints.

Run it with:

```bash
streamlit run main.py
```

3.  In the UI, select:

- sample category: `emoji` or `anime`
- inference model: `vae` or `ddpm`
- number of samples to generate

The app loads the matching checkpoint from `models/`:

- `models/vae_emoji.pt`
- `models/ddpm_unet_emoji.pt`
- `models/vae_anime.pt`
- `models/ddpm_unet_anime.pt`

**NOTED THAT DDPM may take along time on CPU or low performance GPUs**

## Inference Demo



![alt text](demo/demo1.png)

![alt text](demo/demo2.png)