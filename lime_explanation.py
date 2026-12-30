import cv2
import numpy as np

from lime import lime_image
from skimage.segmentation import mark_boundaries, slic


def score_to_probability(score, threshold):
    temperature = max(float(threshold), 1.0)

    probability = 1.0 / (
        1.0 + np.exp(-(score - threshold) / temperature)
    )

    return float(np.clip(probability, 0.001, 0.999))


def create_product_mask(image_rgb):
    """
    Détecte approximativement le produit et exclut le fond blanc.
    """

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Le fond blanc est proche de 255.
    mask = gray < 245

    # Nettoyage du masque.
    mask = mask.astype(np.uint8) * 255

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # On garde la plus grande composante : le produit.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    product_mask = np.zeros_like(mask)

    if contours:
        biggest = max(contours, key=cv2.contourArea)
        cv2.drawContours(
            product_mask,
            [biggest],
            -1,
            255,
            thickness=-1
        )

    return product_mask > 0


def explain_with_lime(
    model,
    device,
    image_bgr,
    threshold,
    num_samples=100
):
    from patchcore_inference import analyze_product

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    product_mask = create_product_mask(image_rgb)

    # Segmentation plus fine et plus régulière.
    segments = slic(
        image_rgb,
        n_segments=80,
        compactness=12,
        sigma=1,
        start_label=0
    )

    # On neutralise les superpixels appartenant au fond.
    for segment_id in np.unique(segments):
        region = segments == segment_id

        if np.mean(product_mask[region]) < 0.5:
            segments[region] = -1

    # Couleur moyenne du produit utilisée pour masquer une région.
    product_pixels = image_rgb[product_mask]

    if len(product_pixels) > 0:
        hide_color = np.mean(product_pixels, axis=0).astype(np.uint8)
    else:
        hide_color = np.array([128, 128, 128], dtype=np.uint8)

    def predict_fn(images):
        predictions = []

        for image_rgb_item in images:
            image_bgr_item = cv2.cvtColor(
                image_rgb_item.astype(np.uint8),
                cv2.COLOR_RGB2BGR
            )

            result = analyze_product(
                model=model,
                device=device,
                bgr_image=image_bgr_item,
                threshold=threshold
            )

            probability = score_to_probability(
                result["score"],
                threshold
            )

            predictions.append([
                1.0 - probability,
                probability
            ])

        return np.asarray(predictions, dtype=np.float32)

    explainer = lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        image_rgb.astype(np.uint8),
        predict_fn,
        segmentation_fn=lambda image: segments,
        top_labels=2,
        hide_color=hide_color,
        num_samples=num_samples,
        random_seed=42
    )

    lime_image_result, lime_mask = (
        explanation.get_image_and_mask(
            label=1,
            positive_only=True,
            num_features=8,
            hide_rest=False
        )
    )

    # Les contributions positives seulement.
    contributions = []

    for superpixel_id, contribution in explanation.local_exp[1]:
        if contribution <= 0:
            continue

        region = segments == superpixel_id

        # Ignore les régions trop éloignées du produit.
        if not np.any(product_mask[region]):
            continue

        y_indices, x_indices = np.where(region)

        if len(x_indices) == 0:
            continue

        contributions.append({
            "superpixel_id": int(superpixel_id),
            "contribution": float(contribution),
            "bbox": [
                int(x_indices.min()),
                int(y_indices.min()),
                int(x_indices.max() - x_indices.min()),
                int(y_indices.max() - y_indices.min())
            ],
            "effect": "augmente l'anomalie"
        })

    contributions.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    # Affichage avec uniquement les régions positives.
    overlay = mark_boundaries(
        lime_image_result / 255.0,
        lime_mask,
        color=(1, 0, 0),
        mode="thick"
    )

    return {
        "lime_overlay": overlay,
        "lime_mask": lime_mask,
        "contributions": contributions[:8]
    }