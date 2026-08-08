import cv2
import numpy as np


def lebar_portal(p1, p2, p3, p4):
    lebar_atas = np.hypot(p3[0] - p1[0], p3[1] - p1[1])
    lebar_bawah = np.hypot(p4[0] - p2[0], p4[1] - p2[1])
    return (lebar_atas + lebar_bawah) / 2.0


class DeteksiGerakanMenutup:

    def __init__(self, rasio_tutup=0.16, rasio_buka=0.30):
        self.rasio_tutup = rasio_tutup
        self.rasio_buka = rasio_buka
        self.sedang_tertutup = False

    def perbarui(self, lebar, lebar_frame):
        ambang_tutup = self.rasio_tutup * lebar_frame
        ambang_buka = self.rasio_buka * lebar_frame

        terpicu = False
        if not self.sedang_tertutup and lebar < ambang_tutup:
            self.sedang_tertutup = True
            terpicu = True
        elif self.sedang_tertutup and lebar > ambang_buka:
            self.sedang_tertutup = False

        return terpicu


def terapkan_filter_pada_poligon(frame, titik_poligon, fungsi_filter):
    h, w = frame.shape[:2]

    x, y, bw, bh = cv2.boundingRect(titik_poligon)
    x, y = max(x, 0), max(y, 0)
    bw = min(bw, w - x)
    bh = min(bh, h - y)
    if bw <= 1 or bh <= 1:
        return frame

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [titik_poligon], 255)
    mask_roi = mask[y : y + bh, x : x + bw]

    roi = frame[y : y + bh, x : x + bw]
    roi_terfilter = fungsi_filter(roi)

    mask_3ch = cv2.cvtColor(mask_roi, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    hasil = (roi_terfilter * mask_3ch + roi * (1 - mask_3ch)).astype(np.uint8)
    frame[y : y + bh, x : x + bw] = hasil
    return frame


def render_portal(frame, p1, p2, p3, p4, fungsi_filter):
    poligon_penuh = np.array([p1, p3, p4, p2], dtype=np.int32)

    terapkan_filter_pada_poligon(frame, poligon_penuh, fungsi_filter)

    cv2.polylines(frame, [poligon_penuh], isClosed=True, color=(255, 255, 255), thickness=1)
    return frame
