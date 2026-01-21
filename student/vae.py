from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAEConfig:
    input_dim: int = 784
    latent_dim: int = 16
    hidden_dim: int = 256
    lr: float = 1e-3
    beta: float = 1.0  # weight on KL
    recon_loss: str = "bce"  # e.g., bce|mse|l1
    enc = None # Placeholder for encoder
    dec = None # Placeholder for decoder
    mu = None  # Placeholder for mu layer
    logvar = None  # Placeholder for logvar layer


class VAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int,
        beta: float = 1.0,
        recon_loss: str = "bce",
    ):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        # Heads: hidden -> mu/logvar
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_dim),
        )
        self.beta = beta
        self.recon_loss = recon_loss

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar


    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return {"logits": logits, "mu": mu, "logvar": logvar, "z": z}



def beta_schedule(step: int, beta_max: float, warmup_steps: int) -> float:
    """
    Compute the beta value for the current training step using a linear warmup schedule.
    
    Args:
        step: Current training step (int)
        beta_max: Maximum beta value to reach after warmup (float)
        warmup_steps: Number of steps over which to linearly increase beta (int)
    
    returns:
        Current beta value (float)
    """
    # Linear warmup: 0 -> beta_max over warmup_steps, then constant
    if warmup_steps <= 0:
        return float(beta_max)
    frac = min(max(step, 0) / float(warmup_steps), 1.0)
    return float(beta_max) * float(frac)



def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Compute KL divergence between q(z|x) and standard Gaussian prior p(z).
    
    Args:
        mu: Mean of the approximate posterior, shape (batch_size, latent_dim)
        logvar: Log variance of the approximate posterior, shape (batch_size, latent_dim)
    
    Returns:
        KL divergence averaged over the batch, scalar tensor
    """
    # KL per sample: 0.5 * sum(mu^2 + exp(logvar) - 1 - logvar)
    kl_per_sample = 0.5 * torch.sum(mu.pow(2) + torch.exp(logvar) - 1.0 - logvar, dim=1)
    return kl_per_sample.mean()




def reconstruction_loss_bernoulli(x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """
    Compute Bernoulli reconstruction loss (binary cross-entropy).
    
    Args:
        x: Original input, shape (batch_size, input_dim)
        logits: Reconstruction logits (before sigmoid), shape (batch_size, input_dim)
    
    Returns:
        Reconstruction loss averaged over the batch, scalar tensor
    """
    # sum over features per sample, mean over batch
    per_sample = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)
    return per_sample.mean()


def reconstruction_loss_gaussian(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """
    Compute Gaussian reconstruction loss (mean squared error).
    
    Args:
        x: Original input, shape (batch_size, input_dim)
        recon: Reconstructed output, shape (batch_size, input_dim)
    
    Returns:
        Reconstruction loss averaged over the batch, scalar tensor
    """
    per_sample = F.mse_loss(recon, x, reduction="none").sum(dim=1)
    return per_sample.mean()


def reconstruction_loss_l1(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """
    Compute L1 reconstruction loss (mean absolute error).
    
    Args:
        x: Original input, shape (batch_size, input_dim)
        recon: Reconstructed output, shape (batch_size, input_dim)
    
    Returns:
        Reconstruction loss averaged over the batch, scalar tensor
    """
    per_sample = F.l1_loss(recon, x, reduction="none").sum(dim=1)
    return per_sample.mean()


def compute_elbo(
    x: torch.Tensor,
    logits: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    recon_loss: str = "bce",
) -> Dict[str, torch.Tensor]:
    """
    Compute the Evidence Lower Bound (ELBO) for the VAE.
    
    The ELBO is: E_q[log p(x|z)] - beta * KL(q(z|x) || p(z))
    We minimize the negative ELBO (maximize ELBO).
    
    Args:
        x: Original input, shape (batch_size, input_dim)
        logits: Reconstruction logits, shape (batch_size, input_dim)
        mu: Mean of latent distribution, shape (batch_size, latent_dim)
        logvar: Log variance of latent distribution, shape (batch_size, latent_dim)
        beta: Weight for KL term (beta-VAE). When beta=1.0, this is standard VAE.
        recon_loss: Type of reconstruction loss ('bce', 'mse', or 'l1')
    
    Returns:
        Dictionary containing:
            - 'loss': Total loss (negative ELBO), computed as recon_loss + beta * kl_loss
            - 'recon_loss': Reconstruction loss component
            - 'kl_loss': KL divergence component (without beta weighting)
    """
    recon_loss = recon_loss.lower().strip()

    if recon_loss == "bce":
        recon = reconstruction_loss_bernoulli(x, logits)
    elif recon_loss == "mse":
        recon = reconstruction_loss_gaussian(x, logits)  # logits is recon here
    elif recon_loss == "l1":
        recon = reconstruction_loss_l1(x, logits)        # logits is recon here
    else:
        raise ValueError(f"Unknown recon_loss='{recon_loss}'. Use 'bce', 'mse', or 'l1'.")

    kl = kl_divergence(mu, logvar)
    loss = recon + float(beta) * kl  # negative ELBO

    return {"loss": loss, "recon_loss": recon, "kl_loss": kl}



def vae_loss(
    x: torch.Tensor,
    logits: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    recon_loss: str = "bce",
) -> Dict[str, torch.Tensor]:
    """
    Wrapper function for computing VAE loss (calls compute_elbo).
    
    Args:
        x: Original input, shape (batch_size, input_dim)
        logits: Reconstruction logits, shape (batch_size, input_dim)
        mu: Mean of latent distribution, shape (batch_size, latent_dim)
        logvar: Log variance of latent distribution, shape (batch_size, latent_dim)
        beta: Weight for KL term (beta-VAE)
        recon_loss: Type of reconstruction loss ('bce', 'mse', or 'l1')
    
    Returns:
        Dictionary containing loss components
    """
    return compute_elbo(x=x, logits=logits, mu=mu, logvar=logvar, beta=beta, recon_loss=recon_loss)


def build_model(cfg: VAEConfig) -> VAE:
    model = VAE(
        input_dim=cfg.input_dim,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        beta=cfg.beta,
        recon_loss=cfg.recon_loss,
    )
    return model
