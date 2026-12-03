import random
import torch
from torchvision import transforms
from torchvision.transforms import functional as tF

AUGMENT_CHOICES = ['none', 'rotation', 'gaussian_noise', 'pixel_dropout', 'colorjitter']


def apply_augment(image: torch.Tensor, mask, augment: str):
    """
    Apply a single augmentation type to an image (and optionally its mask).

    Args:
        image  : (3, H, W) float tensor in [0, 1]
        mask   : (1, H, W) float tensor in [0, 1], or None
        augment: one of AUGMENT_CHOICES

    Returns:
        (image, mask) — mask is returned unchanged for image-only augments.
        After rotation the mask should be re-binarized by the caller if needed.

    Augmentation params:
        rotation     : angle ~ U(-15, 15) deg, applied with p=0.50; mask rotated identically
        gaussian_noise: sigma=0.03, applied with p=0.30; image only
        pixel_dropout : drop_rate=0.03, applied with p=0.30; image only
        colorjitter   : brightness/contrast/saturation/hue=0.2, applied with p=0.50; image only
    """
    if augment == 'none':
        return image, mask

    elif augment == 'rotation':
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            image = tF.rotate(image, angle)
            if mask is not None:
                mask = tF.rotate(mask, angle)

    elif augment == 'gaussian_noise':
        if random.random() < 0.3:
            noise = torch.randn_like(image) * 0.03
            image = torch.clamp(image + noise, 0.0, 1.0)

    elif augment == 'pixel_dropout':
        if random.random() < 0.3:
            # drop 3% of pixels (same spatial pattern across all channels)
            keep = (torch.rand(1, image.shape[1], image.shape[2]) > 0.03).float()
            image = image * keep

    elif augment == 'colorjitter':
        if random.random() < 0.5:
            jitter = transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2)
            image = jitter(image)

    return image, mask
