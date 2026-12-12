"""Measure identity preservation with aligned SFace embedding similarity."""

import numpy as np


class IdentitySimilarity:
    def __init__(self, detector_path, recognizer_path):
        import cv2

        self.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), 0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.cosine = cv2.FaceRecognizerSF_FR_COSINE

    def detect(self, image):
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[..., ::-1])
        self.detector.setInputSize(image.size)
        _, faces = self.detector.detect(bgr)
        return bgr, faces

    def compare(self, foreground, prediction):
        if foreground.size != prediction.size:
            raise ValueError("Identity evaluation requires matched source and output sizes")
        source, candidates = self.detect(foreground)
        output, counterparts = self.detect(prediction)
        if candidates is None or counterparts is None:
            return None

        alpha = np.asarray(foreground.getchannel("A"), dtype=float) / 255
        scores = []
        width, height = foreground.size
        for face in candidates:
            x, y, w, h = face[:4]
            left, right = np.clip([int(x), int(np.ceil(x + w))], 0, width)
            top, bottom = np.clip([int(y), int(np.ceil(y + h))], 0, height)
            scores.append(alpha[top:bottom, left:right].sum())
        best = int(np.argmax(scores))
        if scores[best] <= 0:
            return None
        face = candidates[best]

        left_top = np.maximum(counterparts[:, :2], face[:2])
        right_bottom = np.minimum(
            counterparts[:, :2] + counterparts[:, 2:4], face[:2] + face[2:4]
        )
        intersection = np.maximum(right_bottom - left_top, 0).prod(axis=1)
        union = counterparts[:, 2:4].prod(axis=1) + face[2:4].prod() - intersection
        iou = intersection / np.maximum(union, 1e-6)
        match = int(np.argmax(iou))
        if iou[match] < 0.25:
            return None

        source_embedding = self.recognizer.feature(self.recognizer.alignCrop(source, face)).copy()
        output_embedding = self.recognizer.feature(
            self.recognizer.alignCrop(output, counterparts[match])
        )
        score = self.recognizer.match(source_embedding, output_embedding, self.cosine)
        return float(np.clip(score, -1, 1))
