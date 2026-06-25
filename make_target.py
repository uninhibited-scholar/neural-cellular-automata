"""Generate assets/target.png — a 40×40 RGBA heart."""
from PIL import Image
import os

def heart(size: int = 40) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cx, cy = size / 2.0, size / 2.4
    r = size * 0.34
    for py in range(size):
        for px in range(size):
            nx = (px - cx) / r
            ny = -(py - cy) / r
            if (nx**2 + ny**2 - 1) ** 3 - nx**2 * ny**3 <= 0.0:
                img.putpixel((px, py), (218, 55, 85, 255))
    return img

if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    img = heart(40)
    img.save("assets/target.png")
    print("Saved assets/target.png")
