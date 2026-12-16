"""Automatic floor segmentation and experimental RGB cable candidate detection."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Settings:
    # All lengths refer to the resized processing image, not real-world units.
    process_width: int = 960
    contrast_kernel: int = 25
    contrast_threshold: int = 18
    min_length: float = 65.0
    min_elongation: float = 4.0
    max_width: float = 18.0
    min_edge_fraction: float = 0.04
    min_overlap_pixels: int = 40
    reference_threshold: int = 24
    history_frames: int = 5
    required_hits: int = 3
    tracking_radius: int = 9
    auto_min_contrast: float = 32.0
    auto_boundary_margin: int = 9
    auto_min_elongation: float = 18.0
    auto_min_fill_ratio: float = 0.6


def read_image(path: str | Path) -> np.ndarray:
    """Support Windows paths containing Chinese characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    result = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if result is None:
        raise ValueError(f"Cannot read image: {path}")
    return result


def write_image(path: str | Path, frame: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or '.png', frame)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    data.tofile(str(path))


def resize_frame(frame: np.ndarray, width: int) -> np.ndarray:
    if width < 64:
        raise ValueError('process_width must be at least 64')
    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def polygon_points(points, shape) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        raise ValueError('Each ROI needs at least three normalized [x, y] points')
    if not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
        raise ValueError('ROI coordinates must be finite values between 0 and 1')
    h, w = shape[:2]
    result = np.rint(arr * [w - 1, h - 1]).astype(np.int32)
    if abs(cv2.contourArea(result)) < 1:
        raise ValueError('ROI polygon has zero area')
    return result


def polygon_mask(points, shape) -> np.ndarray:
    result = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(result, [polygon_points(points, shape)], 255)
    return result


def select_polygon(frame: np.ndarray, title: str):
    points = []

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while True:
            canvas = frame.copy()
            if points:
                cv2.polylines(canvas, [np.array(points, np.int32)], True, (0, 255, 255), 2)
                for point in points:
                    cv2.circle(canvas, point, 4, (0, 255, 255), -1)
            cv2.putText(canvas, 'Click corners in order | Right click: undo | Enter: save | Esc: cancel',
                        (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError('ROI selection cancelled')
            if key in (10, 13) and len(points) >= 3:
                h, w = frame.shape[:2]
                normalized = [[x / (w - 1), y / (h - 1)] for x, y in points]
                polygon_points(normalized, frame.shape)
                return normalized
    finally:
        cv2.destroyWindow(title)


class CableDetector:
    def __init__(self, shape, floor_roi=None, corridor_roi=None, settings=None, reference=None,
                 floor_segmenter=None):
        self.settings = settings or Settings()
        s = self.settings
        if not (1 <= s.required_hits <= s.history_frames):
            raise ValueError('Require 1 <= required_hits <= history_frames')
        if s.contrast_kernel < 3 or s.contrast_kernel % 2 != 1:
            raise ValueError('contrast_kernel must be an odd number >= 3')
        if s.tracking_radius < 0:
            raise ValueError('tracking_radius must be nonnegative')
        positive = ('min_length', 'min_elongation', 'max_width', 'min_overlap_pixels')
        if any(getattr(s, name) <= 0 for name in positive):
            raise ValueError('Length, width, elongation, and overlap thresholds must be positive')
        if not 0 <= s.min_edge_fraction <= 1:
            raise ValueError('min_edge_fraction must be between 0 and 1')
        if s.auto_boundary_margin < 0:
            raise ValueError('Invalid automatic floor boundary thresholds')
        if s.auto_min_elongation <= 0 or not 0 <= s.auto_min_fill_ratio <= 1:
            raise ValueError('Invalid automatic cable shape thresholds')
        self.floor_segmenter = floor_segmenter
        if floor_segmenter is None and (floor_roi is None or corridor_roi is None):
            raise ValueError('Provide a floor segmenter or both manual ROI polygons')
        self.floor = polygon_mask(floor_roi, shape) if floor_segmenter is None else np.zeros(shape[:2], np.uint8)
        self.corridor = polygon_mask(corridor_roi, shape) if floor_segmenter is None else self.floor.copy()
        if np.any((self.corridor > 0) & (self.floor == 0)):
            raise ValueError('The walking corridor must be entirely inside the floor ROI')
        self.floor_points = polygon_points(floor_roi, shape) if floor_segmenter is None else None
        self.corridor_points = polygon_points(corridor_roi, shape) if floor_segmenter is None else None
        self.history = deque(maxlen=s.history_frames)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                              (s.contrast_kernel, s.contrast_kernel))
        self.reference = None
        if reference is not None:
            if reference.shape[:2] != tuple(shape[:2]):
                raise ValueError('Reference dimensions must match the processing frame')
            self.reference = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    def process(self, frame):
        s = self.settings
        if frame.shape[:2] != self.floor.shape:
            raise ValueError('Frame dimensions changed during processing')
        if self.floor_segmenter is not None:
            self.floor = self.floor_segmenter.predict(frame)
            self.corridor = self.floor.copy()
        floor_fraction = cv2.countNonZero(self.floor) / self.floor.size
        floor_valid = floor_fraction >= 0.01
        if not floor_valid:
            self.floor[:] = 0
            self.corridor[:] = 0
            self.history.clear()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.GaussianBlur(self.clahe.apply(gray), (3, 3), 0)
        edges = cv2.Canny(enhanced, 50, 150)
        # Both dark and bright narrow objects. Canny supplies supporting edges,
        # while morphology produces filled candidates for overlap measurements.
        dark = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, self.kernel)
        bright = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, self.kernel)
        response = cv2.max(dark, bright)
        binary = np.uint8(response >= s.contrast_threshold) * 255
        if self.floor_segmenter is not None:
            # CLAHE alone exaggerates wood grain. Demand contrast in the original
            # image as well; this also means faint cables can be missed.
            raw = cv2.GaussianBlur(gray, (3, 3), 0)
            raw_dark = cv2.morphologyEx(raw, cv2.MORPH_BLACKHAT, self.kernel)
            raw_bright = cv2.morphologyEx(raw, cv2.MORPH_TOPHAT, self.kernel)
            binary &= np.uint8(cv2.max(raw_dark, raw_bright) >= s.auto_min_contrast) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if self.reference is not None and floor_valid:
            current = cv2.GaussianBlur(gray, (3, 3), 0)
            # Correct a global brightness offset. Local shadows can still cause errors.
            shift = np.median(current[self.floor > 0].astype(np.float32) -
                              self.reference[self.floor > 0].astype(np.float32))
            difference = np.abs(current.astype(np.float32) - self.reference.astype(np.float32) - shift)
            changed = np.uint8(difference >= s.reference_threshold) * 255
            changed = cv2.dilate(changed, np.ones((3, 3), np.uint8))
            binary = cv2.bitwise_and(binary, changed)
        binary = cv2.bitwise_and(binary, self.floor)
        interior = self.floor
        if self.floor_segmenter is not None:
            margin = s.auto_boundary_margin
            interior = cv2.erode(self.floor, np.ones((2*margin+1, 2*margin+1), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=255)
            # Break connections to furniture before extracting components.
            binary = cv2.bitwise_and(binary, interior)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        cable_mask = np.zeros_like(binary)
        near_edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if max(w, h) < s.min_length / math.sqrt(2):
                continue
            local = np.zeros((h, w), np.uint8)
            cv2.drawContours(local, [contour - [x, y]], -1, 255, cv2.FILLED)
            area = cv2.countNonZero(local)
            if area < 5:
                continue
            # Include background around a tight bounding box; otherwise a straight
            # cable touching its crop edges can get a hugely inflated width.
            padded = cv2.copyMakeBorder(local, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            distances = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            # A width estimate insensitive to the bounding box of curved cables.
            width = max(1.0, float(np.percentile(distances[local > 0], 90)) * 2.0)
            length = max(float(cv2.arcLength(contour, True)) / 2.0, float(max(w, h)))
            elongation = length / width
            edge_fraction = cv2.countNonZero(cv2.bitwise_and(near_edges[y:y+h, x:x+w], local)) / area
            if length < s.min_length or width > s.max_width or elongation < s.min_elongation:
                continue
            if edge_fraction < s.min_edge_fraction:
                continue
            if self.floor_segmenter is not None:
                fill_ratio = float(cv2.contourArea(contour)) / (length * width)
                if elongation < s.auto_min_elongation or fill_ratio < s.auto_min_fill_ratio:
                    continue
                contrast_values = cv2.max(raw_dark[y:y+h, x:x+w], raw_bright[y:y+h, x:x+w])[local > 0]
                if float(np.median(contrast_values)) < s.auto_min_contrast:
                    continue
            cable_mask[y:y+h, x:x+w] |= local
            overlap = cv2.countNonZero(cv2.bitwise_and(local, self.corridor[y:y+h, x:x+w]))
            candidates.append({'contour': contour, 'bbox': (x, y, w, h),
                               'length_px': length, 'width_px': width,
                               'overlap_pixels': overlap,
                               'in_path': overlap >= s.min_overlap_pixels})
        hazard = np.zeros_like(binary)
        for candidate in candidates:
            if candidate['in_path']:
                cv2.drawContours(hazard, [candidate['contour']], -1, 255, cv2.FILLED)
        radius = s.tracking_radius
        expanded = cv2.dilate(hazard, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
        self.history.append(expanded > 0)
        votes = np.sum(np.stack(self.history), axis=0)
        # Require both a current candidate and repeated evidence nearby.
        confirmed = (votes >= s.required_hits) & (hazard > 0)
        alert = bool(np.any(confirmed))
        result = frame.copy()
        tint = result.copy()
        tint[self.corridor > 0] = (60, 150, 60)
        result = cv2.addWeighted(result, 0.82, tint, 0.18, 0)
        if self.floor_segmenter is not None:
            boundaries, _ = cv2.findContours(self.floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(result, boundaries, -1, (80, 220, 80), 2)
        else:
            cv2.polylines(result, [self.floor_points], True, (255, 180, 30), 1)
            cv2.polylines(result, [self.corridor_points], True, (80, 220, 80), 2)
        for candidate in candidates:
            color = (0, 0, 255) if candidate['in_path'] else (0, 220, 255)
            cv2.drawContours(result, [candidate['contour']], -1, color, 2)
        location = 'floor' if self.floor_segmenter is not None else 'walking path'
        label = f'WARNING: cable candidate on {location}' if alert else 'No confirmed cable warning'
        if not floor_valid:
            label = 'Floor not identified - detection unavailable'
        cv2.rectangle(result, (0, 0), (result.shape[1], 58), (25, 25, 25), -1)
        cv2.putText(result, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (0, 80, 255) if alert else (230, 230, 230), 2)
        mode = 'AUTO FLOOR' if self.floor_segmenter is not None else 'MANUAL ROI'
        cv2.putText(result, f'{mode} | Candidates: {len(candidates)} | Floor: {floor_fraction:.0%}',
                    (10, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        return {'annotated': result, 'edges': edges, 'response': response,
                'binary': binary, 'cable_mask': cable_mask, 'candidates': candidates,
                'floor_mask': self.floor.copy(), 'floor_valid': floor_valid, 'floor_fraction': floor_fraction,
                'in_path': any(c['in_path'] for c in candidates), 'alert': alert}


def run(args):
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    settings = Settings(**config.get('settings', {}))
    capture = cv2.VideoCapture(str(Path(args.input).resolve()))
    writer = None
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {args.input}')
        ok, first = capture.read()
        if not ok:
            raise ValueError('Video contains no readable frames')
        first = resize_frame(first, settings.process_width)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        manual = args.roi_mode == 'manual' or args.select_roi
        selecting = manual and (args.select_roi or not all(k in config for k in ('floor_roi', 'corridor_roi')))
        if selecting:
            config['floor_roi'] = select_polygon(first, '1. Select visible floor')
            config['corridor_roi'] = select_polygon(first, '2. Select walking corridor inside floor')
        reference = None
        if args.reference:
            reference_image = read_image(args.reference)
            # Never stretch an unrelated reference to fit the current camera frame.
            reference = resize_frame(reference_image, settings.process_width)
            if reference.shape != first.shape:
                raise ValueError('Reference and input video must have the same aspect ratio')
        segmenter = None
        if not manual:
            from floor_segmenter import FloorSegmenter
            print('Automatic floor segmentation enabled. No ROI selection required.', flush=True)
            segmenter = FloorSegmenter(args.floor_model)
        detector = CableDetector(first.shape, config.get('floor_roi'), config.get('corridor_roi'),
                                 settings, reference, floor_segmenter=segmenter)
        if selecting:
            config['settings'] = asdict(settings)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
        output = Path(args.output)
        if output.resolve() == Path(args.input).resolve():
            raise ValueError('Output video must differ from input video')
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output.resolve()), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                 (first.shape[1], first.shape[0]))
        if not writer.isOpened():
            raise ValueError(f'Cannot create output video: {output}')
        csv_path = output.with_suffix('.csv')
        debug_dir = output.parent / (output.stem + '_debug')
        count = warnings = 0
        with csv_path.open('w', newline='', encoding='utf-8-sig') as stream:
            log = csv.writer(stream)
            log.writerow(['frame', 'time_s', 'candidate_count', 'in_path', 'alert', 'max_overlap_pixels',
                          'floor_valid', 'floor_fraction'])
            frame = first
            while True:
                result = detector.process(frame)
                writer.write(result['annotated'])
                overlaps = [c['overlap_pixels'] for c in result['candidates']]
                log.writerow([count, f'{count / fps:.3f}', len(overlaps), int(result['in_path']),
                              int(result['alert']), max(overlaps, default=0), int(result['floor_valid']),
                              f"{result['floor_fraction']:.4f}"])
                warnings += int(result['alert'])
                if args.debug_every > 0 and count % args.debug_every == 0:
                    for name in ('annotated', 'edges', 'response', 'binary', 'cable_mask', 'floor_mask'):
                        write_image(debug_dir / f'{count:06d}_{name}.png', result[name])
                count += 1
                if count % 60 == 0:
                    print(f'Processed {count} frames ...', flush=True)
                if args.preview:
                    cv2.imshow('Cable detector - Q to stop', result['annotated'])
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
                ok, raw = capture.read()
                if not ok:
                    break
                frame = resize_frame(raw, settings.process_width)
        print(f'Processed {count} frames; warning in {warnings} frames.')
        print(f'Video: {output.resolve()}\nCSV: {csv_path.resolve()}')
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.preview or args.select_roi:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Input video path')
    parser.add_argument('--output', default='outputs/cable_result.mp4')
    parser.add_argument('--config', default='roi.json', help='Normalized ROI coordinates and settings')
    parser.add_argument('--select-roi', action='store_true', help='Select and save new polygons interactively')
    parser.add_argument('--roi-mode', choices=('auto', 'manual'), default='auto',
                        help='Default: auto semantic floor; manual uses saved polygons')
    parser.add_argument('--floor-model', default='models/segformer-b0', help='Local floor model directory')
    parser.add_argument('--reference', help='Clean floor image from the SAME fixed camera position')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--debug-every', type=int, default=0, help='Save debug images every N frames; 0 disables')
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, TypeError, cv2.error) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
