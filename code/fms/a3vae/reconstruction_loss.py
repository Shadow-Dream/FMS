"""A³VAE reconstruction and posterior regularization losses."""
from torch.nn import functional as F


def masked_smooth_l1(error, valid):
    frame = F.smooth_l1_loss(error, error.new_zeros(()).expand_as(error), reduction="none")
    frame = frame.flatten(2).mean(-1)
    return ((frame * valid).sum(1) / valid.sum(1)).mean()


def a3vae_loss(model, output, target):
    # L_VAE = L_feat + L_pos + 2.5 L_rel + 1e-4 L_KL.
    # Reduce reconstruction over valid frames and KL over valid latent groups.
    decoded = output.reconstruction
    posterior = output.posterior
    valid = decoded.frame_valid
    feature_error = decoded.normalized.float() - model.normalizer.normalize(target)
    joints = (decoded.raw - target)[..., :66].reshape(*valid.shape, 22, 3)
    relative = joints[:, :, 1:] - joints[:, :, :1]
    mean, logvar = posterior.mean.float(), posterior.logvar.float()
    kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).mean(-1)
    kl = (kl * posterior.latent_valid).sum() / posterior.latent_valid.sum()
    return (masked_smooth_l1(feature_error, valid) + masked_smooth_l1(joints, valid)
            + 2.5 * masked_smooth_l1(relative, valid) + 0.0001 * kl)
