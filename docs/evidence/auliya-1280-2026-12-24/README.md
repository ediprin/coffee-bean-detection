# Kontrol resolusi inferensi YOLO26s-Seg pada Fold A

Protokol dikunci pada [82a3701](https://github.com/ediprin/coffee-bean-detection/commit/82a370184ebea56fa5b01ac007cfe87c3f1ccb0e). Keluaran 1280 memakai bobot T1_HAAR hasil pelatihan yang sama dengan acuan 640, filter ISO, NMS lintas kelas dan 21 kelas aktif. Perubahan resolusi pada inferensi tidak mengukur pelatihan pada 1280.

## Validasi B+C

Pemeriksaan awal 119 foto dan 376 anotasi, 302 di kelas utama. Hasil langsung 1280 adalah 100 benar, Macro-F1 36,48% dan mask mAP50–95 30,99% pada 18 kelas utama. Sebanyak 92 foto dari 23 batch penuh dipulihkan setelah jeda dengan mencocokkan berkas sumber, urutan, ukuran masukan, identitas kelas dan kotak anotasi. Seluruh foto lain diproses menggunakan konfigurasi yang sama. Nilai AP mask dari hitung ulang matriks IoU cocok dengan validator. Waktu pemrosesan parsial tidak digunakan sebagai pengukuran biaya.

Simpan seluruh prediksi dan IoU per foto di [inputs/bc_iso](inputs/bc_iso/). Sidik ada di [inputs/bc_iso.sha256](inputs/bc_iso.sha256). Pengukuran berpasangan, diagnosis anomali penurunan dan evaluasi Grup A dilaporkan terpisah saat selesai.
