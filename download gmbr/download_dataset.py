from icrawler.builtin import BingImageCrawler
import os

# Jumlah gambar per kelas
JUMLAH_GAMBAR = 60

# Lokasi folder dataset
DATASET_DIR = "data/MNIST/raw/data/data/dataset_kustom"

# Kata kunci pencarian
kelas_buah = {
    "apel": "real apple fruit photo",
    "jeruk": "real orange fruit photo",
    "pisang": "real banana fruit photo"
}

for nama_kelas, keyword in kelas_buah.items():
    folder_tujuan = os.path.join(DATASET_DIR, nama_kelas)
    os.makedirs(folder_tujuan, exist_ok=True)

    print(f"Sedang download gambar {nama_kelas}...")

    crawler = BingImageCrawler(storage={"root_dir": folder_tujuan})
    crawler.crawl(
        keyword=keyword,
        max_num=JUMLAH_GAMBAR,
        min_size=(200, 200),
        file_idx_offset=0
    )

print("Selesai download semua gambar buah.")