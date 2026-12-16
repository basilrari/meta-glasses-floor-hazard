"""Local semantic floor segmentation with SegFormer B0 (ADE20K)."""
import json
from pathlib import Path

import cv2
import numpy as np


class FloorSegmenter:
    def __init__(self, folder='models/segformer-b0', min_probability=0.35):
        import onnxruntime as ort

        folder = Path(folder)
        if (folder / 'model.onnx').exists():
            model_path = folder / 'model.onnx'
            config_path = folder / 'config.json'
            processor_path = folder / 'preprocessor_config.json'
        elif (folder / 'segformer_floor.onnx').exists():
            model_path = folder / 'segformer_floor.onnx'
            config_path = folder / 'segformer_floor.config.json'
            processor_path = folder / 'segformer_floor.preprocessor.json'
        else:
            raise ValueError('Floor model missing. Expected model.onnx or segformer_floor.onnx in ' + str(folder))
        config = json.loads(config_path.read_text(encoding='utf-8'))
        processor = json.loads(processor_path.read_text(encoding='utf-8'))
        self.floor_id = next(int(k) for k, v in config['id2label'].items() if v == 'floor')
        self.mean = np.array(processor['image_mean'], np.float32)
        self.std = np.array(processor['image_std'], np.float32)
        self.size = (processor['size']['width'], processor['size']['height'])
        self.scale = processor.get('rescale_factor', 1.0 / 255)
        self.min_probability = min_probability
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(model_path), options,
                                           providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame):
        rgb = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        image = (rgb.astype(np.float32) * self.scale - self.mean) / self.std
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        labels = logits.argmax(axis=0)
        exp = np.exp(logits - logits.max(axis=0, keepdims=True))
        probability = exp[self.floor_id] / exp.sum(axis=0)
        mask = np.uint8((labels == self.floor_id) & (probability >= self.min_probability)) * 255
        h, w = frame.shape[:2]
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        # Close small segmentation gaps over thin cables, but keep furniture excluded.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        clean = np.zeros_like(mask)
        for label in range(1, n):
            if stats[label, cv2.CC_STAT_AREA] >= h * w * 0.005:
                clean[components == label] = 255
        clean = cv2.erode(clean, np.ones((3, 3), np.uint8))
        # An empty mask is intentional: do not silently guess a rectangle.
        return clean
