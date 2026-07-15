from icrawler.builtin import BingImageCrawler
import os

TARGET = 50

DATASET_DIR = "data/MNIST/raw/data/data/dataset_kustom"

keywords = {
    "apel": "fresh apple fruit real photo",
    "jeruk": "fresh orange fruit real photo",
    "pisang": "fresh banana fruit real photo"
}

def hitung_gambar(folder):
    if not os.path.exists(folder):
        return 0

    ekstensi = (".jpg", ".jpeg", ".png")
    return len([
        f for f in os.listdir(folder)
        if f.lower().endswith(ekstensi)
    ])

for kelas, keyword in keywords.items():
    folder = os.path.join(DATASET_DIR, kelas)
    os.makedirs(folder, exist_ok=True)

    jumlah_sekarang = hitung_gambar(folder)
    kurang = TARGET - jumlah_sekarang

    print(f"{kelas}: sekarang {jumlah_sekarang}, kurang {kurang}")

    if kurang <= 0:
        print(f"{kelas} sudah cukup.")
        continue

    crawler = BingImageCrawler(storage={"root_dir": folder})
    crawler.crawl(
        keyword=keyword,
        max_num=kurang + 10,
        min_size=(200, 200),
        file_idx_offset=jumlah_sekarang + 1
    )

print("Selesai menambah gambar sampai mendekati 50 per kelas.")