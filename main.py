import cv2
import mediapipe as mp

from hand_tracking import UJUNG_TELUNJUK, UJUNG_IBU_JARI
from geometry import render_portal, lebar_portal, DeteksiGerakanMenutup
from filters import DAFTAR_FILTER


def main():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(
            "Tidak dapat membuka kamera. Periksa indeks kamera atau izin akses."
        )

    indeks_filter = 0
    detektor_penutupan = DeteksiGerakanMenutup()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        tangan_kiri = None
        tangan_kanan = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                label_mentah = handedness.classification[0].label
                label = "Right" if label_mentah == "Left" else "Left"

                if label == "Left":
                    tangan_kiri = hand_landmarks
                else:
                    tangan_kanan = hand_landmarks

        if tangan_kiri is not None and tangan_kanan is not None:
            lm_kiri = tangan_kiri.landmark
            lm_kanan = tangan_kanan.landmark

            p1 = (lm_kiri[UJUNG_TELUNJUK].x * w, lm_kiri[UJUNG_TELUNJUK].y * h)
            p2 = (lm_kiri[UJUNG_IBU_JARI].x * w, lm_kiri[UJUNG_IBU_JARI].y * h)
            p3 = (lm_kanan[UJUNG_TELUNJUK].x * w, lm_kanan[UJUNG_TELUNJUK].y * h)
            p4 = (lm_kanan[UJUNG_IBU_JARI].x * w, lm_kanan[UJUNG_IBU_JARI].y * h)

            lebar = lebar_portal(p1, p2, p3, p4)

            if detektor_penutupan.perbarui(lebar, w):
                indeks_filter = (indeks_filter + 1) % len(DAFTAR_FILTER)

            frame = render_portal(frame, p1, p2, p3, p4, DAFTAR_FILTER[indeks_filter])

        cv2.imshow(" ", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
