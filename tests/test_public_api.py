import torch
from student.vae import (
    VAEConfig, 
    build_model, 
    vae_loss, 
    kl_divergence,
    reconstruction_loss_bernoulli,
    reconstruction_loss_gaussian,
    reconstruction_loss_l1,
    compute_elbo
)

def test_build_model_and_forward():
    cfg = VAEConfig(input_dim=784, latent_dim=8, hidden_dim=64)
    model = build_model(cfg)
    x = torch.rand(2, 784)
    out = model(x)
    assert "logits" in out and "mu" in out and "logvar" in out
    assert out["logits"].shape == (2, 784)
    assert out["mu"].shape == (2, 8)
    assert out["logvar"].shape == (2, 8)

def test_loss_runs():
    cfg = VAEConfig(input_dim=784, latent_dim=8, hidden_dim=64)
    model = build_model(cfg)
    x = torch.rand(4, 784)
    out = model(x)
    d = vae_loss(x, out["logits"], out["mu"], out["logvar"])
    assert d["loss"].isfinite().item()
    assert "recon_loss" in d
    assert "kl_loss" in d


def test_beta_weighting():
    """Test that beta parameter properly weights KL divergence."""
    batch_size = 4
    input_dim = 784
    latent_dim = 8
    
    x = torch.rand(batch_size, input_dim)
    logits = torch.randn(batch_size, input_dim)
    mu = torch.randn(batch_size, latent_dim)
    logvar = torch.randn(batch_size, latent_dim)
    
    # Test with different beta values
    result_beta1 = compute_elbo(x, logits, mu, logvar, beta=1.0, recon_loss="bce")
    result_beta2 = compute_elbo(x, logits, mu, logvar, beta=2.0, recon_loss="bce")
    result_beta05 = compute_elbo(x, logits, mu, logvar, beta=0.5, recon_loss="bce")
    
    # KL should be the same
    assert torch.allclose(result_beta1["kl_loss"], result_beta2["kl_loss"], atol=1e-6)
    assert torch.allclose(result_beta1["kl_loss"], result_beta05["kl_loss"], atol=1e-6)
    
    # Reconstruction loss should be the same
    assert torch.allclose(result_beta1["recon_loss"], result_beta2["recon_loss"], atol=1e-6)
    
    # Total loss should differ based on beta weighting
    expected_loss_beta2 = result_beta1["recon_loss"] + 2.0 * result_beta1["kl_loss"]
    expected_loss_beta05 = result_beta1["recon_loss"] + 0.5 * result_beta1["kl_loss"]
    
    assert torch.allclose(result_beta2["loss"], expected_loss_beta2, atol=1e-5)
    assert torch.allclose(result_beta05["loss"], expected_loss_beta05, atol=1e-5)