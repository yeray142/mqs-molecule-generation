"""Training loops.

``vae_trainer`` (paper §2.4.1) and ``gan_trainer`` (§2.4.2) are the real
loops; ``wgan_gp`` holds the WGAN-GP losses they share. ``latent_style_gan``
is configuration and circuit wiring only -- see its module docstring.
"""
