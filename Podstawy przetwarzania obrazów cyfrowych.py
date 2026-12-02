import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np

URL = "https://thumb.wikimedia.org/wikipedia/commons/thumb/2/2e/Lemon%2C_DSCF2773.jpg/500px-Lemon%2C_DSCF2773.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail"

LOCAL_PATH = None #"Tu możemy wstawić ścieżkę do lokalnego pliku, np. 'Lemon.jpg'"


def load_image(url=None, path=None):
    """Zwraca obraz jako tablicę numpy w formacie RGB."""
    if path:
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(f"Nie można wczytać pliku: {path}")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (zadanie-obrazy)"})
        with urllib.request.urlopen(req) as resp:
            data = np.asarray(bytearray(resp.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Nie udało się zdekodować obrazu z URL.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


img = load_image(URL, LOCAL_PATH)
print("Wczytano obraz, kształt (wysokość, szerokość, kanały):", img.shape)

plt.figure(figsize=(6, 6))
plt.imshow(img)
plt.title(f"Obraz oryginalny {img.shape[1]}x{img.shape[0]}")
plt.axis("off")
plt.show()

h, w = img.shape[:2]
small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
print("Po zmniejszeniu i konwersji:", gray.shape)


rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
print("Po obrocie o 90°:", rotated.shape)


fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(img)
axes[0].set_title("Oryginał")
axes[0].axis("off")
axes[1].imshow(rotated, cmap="gray")
axes[1].set_title(f"Wynik: 50%, grayscale, obrót 90° ({rotated.shape[1]}x{rotated.shape[0]})")
axes[1].axis("off")
plt.tight_layout()
plt.show()


print("Typ danych:", rotated.dtype)
print("Kształt macierzy:", rotated.shape)
print("Zakres wartości: min =", rotated.min(), ", max =", rotated.max())
print("\nMacierz obrazu (skrócony wydruk):")
print(rotated)

print("\nFragment 10x10 (lewy górny róg):")
np.set_printoptions(linewidth=200)
print(rotated[:10, :10])
