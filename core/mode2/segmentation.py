import cv2
import numpy as np

import config
from core.common.segmentation_utils import (preprocess, sigmoid, softmax, filter_components,
                                            scale_contours, find_cell_centers)

CLASS_NAMES = config.MODE2_CLASS_NAMES


class MultiLabelSegmentationProcessor:
    def __init__(self, conf_threshold=None,
                 min_component_area=None):
        self.conf_threshold = conf_threshold
        self.min_component_area = min_component_area

    def process(self, img, model):
        """Run multi-label segmentation.

        Supports both:
        1. 4-class Softmax models (Channel 0: Background, 1: A549, 2: NK, 3: Undefine)
        2. Legacy 3-class Sigmoid models (Channel 0: A549, 1: NK, 2: Undefine)

        Returns a ``seg_data`` dict with keys ``masks``, ``contours``, ``peaks``,
        ``cell_boxes`` (``(x1, y1, x2, y2, label)``) and ``class_counts``.
        """
        input_w, input_h = model.get_input_size()
        orig_h, orig_w = img.shape[:2]

        img_resized, img_tensor = preprocess(img, input_w, input_h)
        raw_output = model.inference(img_tensor)

        raw_squeeze = raw_output.squeeze()
        if raw_squeeze.ndim == 2:
            raw_squeeze = np.expand_dims(raw_squeeze, axis=0)

        num_raw_channels = raw_squeeze.shape[0]

        scale_x = orig_w / input_w
        scale_y = orig_h / input_h

        class_masks_orig = {}
        class_contours = {}
        class_peaks = {}
        class_counts = {name: 0 for name in CLASS_NAMES}
        cell_boxes = []

        if num_raw_channels >= 4:
            # -------------------------------------------------------------
            # 4-Class Softmax Architecture:
            # Channel 0: Background, 1: A549, 2: NK, 3: Undefine
            # -------------------------------------------------------------
            prob_maps = softmax(raw_squeeze, axis=0)
            pred_cls = np.argmax(prob_maps, axis=0)

            # Map foreground class names to their 1-based softmax channel indices
            target_mapping = [("a549", 1), ("nk", 2), ("undefine", 3)]

            for label_name, c_idx in target_mapping:
                # Determine confidence threshold for this class
                if isinstance(self.conf_threshold, (int, float)):
                    th = float(self.conf_threshold)
                elif isinstance(self.conf_threshold, dict):
                    th = float(self.conf_threshold.get(label_name, config.MODE2_CONF_THRESHOLD))
                else:
                    th = float(config.MODE2_CLASS_CONF_THRESHOLDS.get(label_name, config.MODE2_CONF_THRESHOLD))

                # Pixel is active if argmax is this class AND probability exceeds threshold
                is_active = (pred_cls == c_idx) & (prob_maps[c_idx] > th)
                binary_mask = is_active.astype(np.uint8) * 255

                # Determine minimum component area for this class
                if isinstance(self.min_component_area, (int, float)):
                    min_area = int(self.min_component_area)
                elif isinstance(self.min_component_area, dict):
                    min_area = int(self.min_component_area.get(label_name, config.MODE2_MIN_COMPONENT_AREA))
                else:
                    min_area = int(config.MODE2_CLASS_MIN_AREAS.get(label_name, config.MODE2_MIN_COMPONENT_AREA))

                clean_mask, labels, stats, centroids, valid_ids = filter_components(binary_mask, min_area)
                class_masks_orig[label_name] = cv2.resize(clean_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

                scaled_contours, boxes = scale_contours(clean_mask, scale_x, scale_y)
                class_contours[label_name] = scaled_contours
                cell_boxes.extend(box + (label_name,) for box in boxes)

                peaks = find_cell_centers(labels, stats, centroids, valid_ids, img_resized, scale_x, scale_y)
                class_peaks[label_name] = peaks
                class_counts[label_name] = len(peaks)

        else:
            # -------------------------------------------------------------
            # Legacy 3-Class Sigmoid Architecture:
            # Channel 0: A549, 1: NK, 2: Undefine
            # -------------------------------------------------------------
            prob_maps = sigmoid(raw_squeeze)
            num_channels = min(len(CLASS_NAMES), prob_maps.shape[0])

            for c_idx in range(num_channels):
                label_name = CLASS_NAMES[c_idx]

                if isinstance(self.conf_threshold, (int, float)):
                    th = float(self.conf_threshold)
                elif isinstance(self.conf_threshold, dict):
                    th = float(self.conf_threshold.get(label_name, config.MODE2_CONF_THRESHOLD))
                else:
                    th = float(config.MODE2_CLASS_CONF_THRESHOLDS.get(label_name, config.MODE2_CONF_THRESHOLD))

                # Binary mask generation with competitive dominance for undefined label
                if label_name == "undefine" and num_channels >= 3:
                    is_active = (prob_maps[c_idx] > th) & (prob_maps[c_idx] >= prob_maps[0]) & (prob_maps[c_idx] >= prob_maps[1])
                else:
                    is_active = (prob_maps[c_idx] > th)

                binary_mask = is_active.astype(np.uint8) * 255

                if isinstance(self.min_component_area, (int, float)):
                    min_area = int(self.min_component_area)
                elif isinstance(self.min_component_area, dict):
                    min_area = int(self.min_component_area.get(label_name, config.MODE2_MIN_COMPONENT_AREA))
                else:
                    min_area = int(config.MODE2_CLASS_MIN_AREAS.get(label_name, config.MODE2_MIN_COMPONENT_AREA))

                clean_mask, labels, stats, centroids, valid_ids = filter_components(binary_mask, min_area)
                class_masks_orig[label_name] = cv2.resize(clean_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

                scaled_contours, boxes = scale_contours(clean_mask, scale_x, scale_y)
                class_contours[label_name] = scaled_contours
                cell_boxes.extend(box + (label_name,) for box in boxes)

                peaks = find_cell_centers(labels, stats, centroids, valid_ids, img_resized, scale_x, scale_y)
                class_peaks[label_name] = peaks
                class_counts[label_name] = len(peaks)

        return {
            "masks": class_masks_orig,
            "contours": class_contours,
            "peaks": class_peaks,
            "cell_boxes": cell_boxes,
            "class_counts": class_counts,
        }
