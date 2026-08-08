import cv2
import numpy as np


def filter_1(roi: np.ndarray) -> np.ndarray:
    abu = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    out = np.zeros_like(roi)
    out[abu < 60] = (15, 8, 10)
    out[(abu >= 60) & (abu < 130)] = (118, 30, 214)
    out[(abu >= 130) & (abu < 195)] = (35, 140, 235)
    out[abu >= 195] = (235, 240, 240)
    return out


def filter_2(roi: np.ndarray) -> np.ndarray:
    abu = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = abu.shape
    sel = 6
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (xx % sel) - sel / 2
    cy = (yy % sel) - sel / 2
    jarak_pusat = np.sqrt(cx ** 2 + cy ** 2)
    radius = (1 - abu / 255.0) * (sel / 1.4)
    mask_titik = jarak_pusat < radius
    out = np.full_like(roi, 245)
    out[mask_titik] = (15, 15, 15)
    return out


def filter_3(roi: np.ndarray) -> np.ndarray:
    geser = 6
    b, g, r = cv2.split(roi)
    r_geser = np.roll(r, -geser, axis=1)
    b_geser = np.roll(b, geser, axis=1)
    out = cv2.merge([b_geser, g, r_geser])
    out[::3, :, :] = (out[::3, :, :] * 0.72).astype(np.uint8)
    return out


def filter_5(roi: np.ndarray) -> np.ndarray:
    abu = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(abu, cv2.COLORMAP_JET)


def filter_6(roi: np.ndarray) -> np.ndarray:
    h, w = roi.shape[:2]
    kernel_sepia = np.array(
        [
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ]
    )
    sepia = cv2.transform(roi, kernel_sepia)
    sepia = np.clip(sepia, 0, 255).astype(np.uint8)

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cy, cx = h / 2, w / 2
    jarak = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    jarak_maks = np.sqrt(cx ** 2 + cy ** 2) or 1.0
    vinyet = np.clip(1 - 0.5 * (jarak / jarak_maks), 0, 1)[..., None]

    out = (sepia * vinyet).astype(np.uint8)
    noise = np.random.randint(0, 25, out.shape, dtype=np.uint8)
    out = cv2.add(out, noise)
    return out


def filter_putih(roi: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(roi, (35, 35), 0)
    putih = np.full_like(roi, 255)
    out = cv2.addWeighted(blur, 0.55, putih, 0.45, 0)
    return out


def filter_merah_muda(roi: np.ndarray) -> np.ndarray:
    abu = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = abu.shape
    sel = 5
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (xx % sel) - sel / 2
    cy = (yy % sel) - sel / 2
    jarak_pusat = np.sqrt(cx ** 2 + cy ** 2)
    radius = (1 - abu / 255.0) * (sel / 1.3)
    mask_titik = jarak_pusat < radius

    out = np.full_like(roi, (215, 190, 245))
    out[mask_titik] = (55, 20, 130)
    return out


def filter_grid(roi: np.ndarray) -> np.ndarray:
    out = roi.copy()
    h, w = out.shape[:2]
    langkah = 22
    warna = (235, 235, 235)

    overlay = out.copy()
    for x in range(0, w, langkah):
        cv2.line(overlay, (x, 0), (x, h), warna, 1)
    for y in range(0, h, langkah):
        cv2.line(overlay, (0, y), (w, y), warna, 1)

    out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)
    return out


DAFTAR_FILTER = [
    filter_grid,
    filter_1,
    filter_2,
    filter_3,
    filter_5,
    filter_6,
    filter_putih,
    filter_merah_muda,
]
