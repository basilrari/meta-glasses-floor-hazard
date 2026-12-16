# Floor Hazard Detection for Meta Ray-Ban Glasses

A walking-safety assistant for elderly users. It runs on the phone. No cloud, and no frame leaves the device.

```
camera frame
   │
   └─► Stage 1   SegFormer
          finds the floor
          │
          ├─► Stage 2   YOLO
          │      rug, wet patch, step (cable as backup)
          │
          └─► Stage 2   OpenCV
                 cable, on that floor
```

- **SegFormer** finds the floor. Desktop only.
- **YOLO** finds the rug, the wet patch, and the step (cable as backup). This is what the phone runs.
- **OpenCV** finds the cable on that floor. Desktop only.

```
python infer.py --mobile  frame.jpg out.png
python infer.py --desktop frame.jpg out.png
```

`--mobile` is the phone: YOLO only, no SegFormer and no OpenCV. `--desktop` runs all three.

## Repository

```
models/segformer_floor.onnx        Stage 1, floor
models/hazard_step_rug_wet.onnx    Stage 2, YOLO
cable/floor_segmenter.py           SegFormer
cable/cable_detector.py            OpenCV
python/infer.py                    reference inference
```

The YOLO model is this project's work. SegFormer and the OpenCV cable detector are our teammate's module, included here as shipped.
