# Catatan sumber dan pembanding eksternal

Sumber primer berupa arsip proyek `splits_metadata_results_scripts.zip` dari *Annotated Robusta Coffee Bean Defect Dataset for Instance Segmentation — Version 2*. Berkas README.txt mencantumkan Yudha Alif Auliya, Jenq-Shiou Leu, Isti Fadah, Yustri Baihaqi, Adila Chusnul Fatiyah dan Muhammad Burhanuddin Fauzi sebagai kontributor, dengan catatan bahwa daftar masih menunggu konfirmasi. Lisensi data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sidik arsip dan dua tabel asal tercantum di [input.json](input.json). DOI versi pertama dalam arsip mengacu ke rilis terdahulu. Status publikasi artikel pendamping dan DOI rilis kedua tidak diverifikasi secara terpisah di sini.

Manifest v4 memisahkan A (V1 satu objek dari atas, V2 sudut 45 derajat), B (V3 jarak dekat dan V4 beberapa objek sekelas), serta C (V5 objek bersentuhan). Foto bisa merupakan tampilan berulang dari benda yang sama. Foto identik disaring lewat sidik JPEG. Pemeriksaan kemiripan visual pada B dan C dilaporkan [terpisah](../SENSITIVITY.md).

## Pengolahan ulang hasil penulis dataset

[18 hasil](author_runs.csv) berasal dari dua tabel `results/` dalam arsip. Skrip [hmr_abc_author.py](../../../../tools/hmr_abc_author.py) mencocokkan model, kelompok uji, seed dan ukuran 640. Tabel tanpa pembedaan kelas dibatasi pada pelatihan dengan 21 kelas dan ketiga kelompok resmi. Enam hasil pembagian acak dikeluarkan. [Rata-rata](author_means.csv) menggunakan tiga seed per kelompok. Nilai asli dibulatkan oleh pembuat arsip.

| Model | Fold | Mask mAP50–95 kelas 0–17 | Seluruh 21 kelas | Tanpa membedakan kelas |
|---|---|---:|---:|---:|
| YOLO11s-Seg | A | 28,90% | 29,35% | 75,01% |
| YOLO11s-Seg | B | 44,39% | 44,52% | 81,71% |
| YOLO11s-Seg | C | 40,76% | 40,84% | 85,97% |
| YOLO26s-Seg | A | 31,28% | 31,02% | 75,08% |
| YOLO26s-Seg | B | 40,27% | 40,71% | 82,16% |
| YOLO26s-Seg | C | 40,93% | 41,35% | 86,39% |

Pengabaian kelas mengubah pencocokan, pemeringkatan dan perataan AP. Selisih ini mendukung perlunya menguji klasifikasi secara terpisah, tetapi tidak dapat ditafsirkan sebagai persentase kesalahan kelas. Angka ini milik penulis dataset. Seluruh hasil T1_HAAR dan pengklasifikasi dalam eksperimen proyek memiliki konfigurasi tersendiri sehingga perbandingan langsung antarsumber tidak mengisolasi pengaruh metode.
