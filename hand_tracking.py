import numpy as np

PERGELANGAN = 0
UJUNG_IBU_JARI, PANGKAL_IBU_JARI = 4, 2
UJUNG_TELUNJUK, PANGKAL_TELUNJUK = 8, 5
UJUNG_TENGAH, PANGKAL_TENGAH = 12, 9
UJUNG_MANIS, PANGKAL_MANIS = 16, 13
UJUNG_KELINGKING, PANGKAL_KELINGKING = 20, 17


def _jarak(lm, i, j, w, h):
    a = np.array([lm[i].x * w, lm[i].y * h])
    b = np.array([lm[j].x * w, lm[j].y * h])
    return np.linalg.norm(a - b)


def dapatkan_jari_terentang(hand_landmarks, w, h):
    lm = hand_landmarks.landmark

    def terentang(ujung, pangkal):
        return _jarak(lm, ujung, PERGELANGAN, w, h) > _jarak(lm, pangkal, PERGELANGAN, w, h) * 1.3

    return {
        "ibu_jari": terentang(UJUNG_IBU_JARI, PANGKAL_IBU_JARI),
        "telunjuk": terentang(UJUNG_TELUNJUK, PANGKAL_TELUNJUK),
        "tengah": terentang(UJUNG_TENGAH, PANGKAL_TENGAH),
        "manis": terentang(UJUNG_MANIS, PANGKAL_MANIS),
        "kelingking": terentang(UJUNG_KELINGKING, PANGKAL_KELINGKING),
    }
