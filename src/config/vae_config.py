class VaeConfig():

  # TRAINING PRAMETERS
  VAE_IMG_SIZE = 64
  VAE_BATCH = 512
  VAE_EPOCHS = 50          # increase for higher fidelity
  VAE_LATENT = 128
  VAE_BETA = 0.5            # beta-VAE weighting on the KL term
  VAE_LR = 2e-3
  VAE_BASE_CH = 32


vae_config = VaeConfig()