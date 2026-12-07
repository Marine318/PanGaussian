import numpy as np
import cv2


def get_boundary(mask, kernel_size_erode=5):
    kernel_erode = np.ones((kernel_size_erode, kernel_size_erode), np.uint8)
    mask = np.float32(mask)
    mask = mask - cv2.erode(mask, kernel_erode, iterations=1)
    return mask > 0


def vis_mask(image, masks, colors=None):
    if colors is None:
        colors = np.random.rand(len(masks), 3)  # plt.cm.hsv(np.linspace(0, 1, masks.max() + 1))[:, :3]
    image_copy = image.copy()
    for mask_id in np.unique(masks):
        if mask_id == -1:
            continue
        mask = masks == mask_id
        color = colors[mask_id] * 255
        image_copy[mask] = np.uint8(image[mask] * 0.3 + 255.0 * 0.7 * colors[mask_id])
        boundary = get_boundary(np.uint8(mask * 255.0), kernel_size_erode=3)
        image_copy[boundary] = np.uint8(255.0 * colors[mask_id] * 0.75)
    # bounding boxes and ID text are disabled for cleaner visualization
    return image_copy
