# Deteksi cacat kopi dengan YOLO26-Seg dan klasifikasi ulang per objek

**Laporan eksperimen dan draf Bab III–IV · 19 Desember 2026 · Auliya Robusta**

**Keputusan riset.** Prioritaskan pengujian klasifikasi ulang dari foto asli. Pertahankan LIN55 sebagai acuan tetap. Bandingkan crop RGB biasa dengan crop yang latarnya diredam, serta kontrol resolusi rendah yang juga dilatih pada resolusi tersebut. Manfaat khusus untuk tiga kelas cacat lokal dan ketahanan lintas kelompok akuisisi masih harus diuji. HMR adalah nama kerja paket eksperimen.

## Bab III · Metode dan ruang lingkup

**Pemisahan data.** Validasi Fold A memakai 119 foto dari grup pengembangan B dan C. Sebanyak 676 foto lainnya digunakan sebagai inventaris latih. Keanggotaan direkonstruksi dari arsip B/C yang diverifikasi melalui SHA-256 dan daftar sidik jari anotasi validasi. Urutan latih historis tidak direkonstruksi. Tidak ada berkas gambar identik secara biner di antara kedua bagian ini. Pemeriksaan tersebut tidak menyingkirkan kemiripan visual atau kemungkinan objek fisik yang sama. Nama folder awal seperti source/test tidak menentukan peran foto dalam pembagian resmi. Foto Grup A tidak dibuka pada pengujian ini.

**Objek penelitian.** Ada 376 anotasi dalam 21 kelas. Hasil utama mengikuti protokol repositori pada 302 objek dalam 18 kelas, termasuk biji normal. Tiga kelas tanah/batu/ranting dengan ID 18–20 dilaporkan terpisah karena potensi penggunaan ulang objek. Dari 198 objek biji, 70 termasuk tiga kelas lokal, yaitu berlubang lebih dari satu, berlubang satu, dan bertutul. Sebanyak 104 objek lainnya termasuk kelas kulit.

**Sistem acuan.** YOLO26s-Seg T1_HAAR menggunakan Haar dan MASK2. ISO adalah filter isotropik pada inferensi detektor. Kontrol TOP1 dan sistem dua tahap memakai keluaran awal yang sama. Kotak, mask dan posisi objek tidak digeser oleh classifier. ROI dikembalikan ke koordinat foto asli, dengan pemetaan terpisah untuk grid mask. Latar crop diredam dengan faktor 0,35 pada acuan terkoreksi. ConvNeXt-Tiny menerima crop 224 × 224 dan empat fitur geometri relatif melalui cabang MLP. Bobot detektor tetap, tiga classifier ROI V2 memakai seed 0, 1, dan 2.

**Aturan keputusan.** Proposal berskor minimal 0,05 memperoleh skor LIN55 sebesar 0,45 kali skor sigmoid detektor ditambah 0,55 kali probabilitas softmax classifier per kelas. Label akhir mengikuti skor tertinggi. Proposal di bawah ambang ini mempertahankan hasil awal. Pergeseran skor dapat mengubah objek yang lolos ambang evaluasi dan pasangan yang dipilih. Perubahan AP dengan kotak dan mask tetap mencerminkan perubahan kelas serta urutan skor.

**Evaluasi.** Pada ambang 0,25, pencocokan satu-ke-satu memaksimalkan jumlah pasangan dengan IoU kotak minimal 0,50, lalu total IoU, tanpa melihat kelas. Jumlah benar memakai seluruh GT utama sebagai penyebut. Macro-F1 menghitung rata-rata 2TP/(jumlah prediksi + jumlah GT) per kelas utama, termasuk prediksi tanpa pasangan dan salah kelas. Kolom tanpa pasangan mencakup semua 21 kelas. AP menggunakan Ultralytics 8.4.210, IoU 0,50–0,95, ambang awal 0,001 dan maksimum 300 prediksi. Mask mAP18 membobot kelas secara setara. AP tanpa kelas menggabungkan seluruh 21 kelas. Selisih kedua AP ini tidak dapat langsung diartikan sebagai persentase kesalahan klasifikasi.

**Ketidakpastian.** Bootstrap berpasangan mengambil ulang 119 foto sebanyak 5.000 kali dengan seed 26019. Foto yang sama dipakai pada semua kondisi dan seed classifier dalam satu pengulangan. Macro-F1 dihitung ulang per seed sebelum dirata-ratakan. Kelas dengan penyebut nol dalam sebuah pengulangan dilewati. Interval persentil 95% menggambarkan variasi antar-foto pada validasi ini. Perbandingan eksploratif tidak dikoreksi untuk pengujian berganda. Interval tidak mengukur ketidakpastian antar-detektor atau antar-grup.

## Bab IV · Hasil dan pembahasan

### 1. Koreksi koordinat dan efek klasifikasi ulang

| Sistem dengan detektor T1_HAAR + ISO | Macro-F1 18 | Mask mAP18 | Benar / 302 | Lokal / 70 | Tanpa pasangan |
|---|---:|---:|---:|---:|---:|
| TOP1 | 88,70% | 83,62% | 270 | 61 | 3 |
| LIN55, ROI terkoreksi | 91,94% | 87,58% | 281 | 62,67 | 7,67 |
| Skor classifier saja pada proposal yang memenuhi ambang | 89,63% | 85,76% | 274 | 60,67 | 8 |
| LIN55, crop RGB tanpa peredaman | 92,55% | 88,04% | 283 | 64 | 8 |
| LIN55, detail dibatasi ke 640 | 81,37% | 77,21% | 248 | 60,33 | 7,33 |

Jumlah pecahan menyatakan rata-rata tiga classifier. LIN55 terkoreksi menghasilkan 279, 282, dan 282 objek benar. Rata-rata 15 kesalahan TOP1 diperbaiki dan 4 kesalahan baru muncul. Perubahan Macro-F1 mencapai +3,24 poin persentase dengan interval 95% [+0,86, +6,83]. Mask mAP18 naik +3,95 poin berdasarkan nilai sebelum pembulatan. Simpangan baku antar-seed classifier masing-masing 0,49 dan 0,44 poin. Jumlah prediksi tanpa pasangan bertambah. Penggunaan untuk menghitung cacat memerlukan pemeriksaan duplikasi.

Sebanyak 300 dari 302 objek utama memiliki pasangan pada TOP1, dengan 30 salah kelas dan dua objek luput. AP kotak tanpa kelas mencapai 98,00% dan AP mask tanpa kelas 93,49%. Pada ambang ini, kesalahan label menyumbang bagian terbesar dari objek utama yang gagal dikenali. Kesimpulan ini berasal dari hitungan pasangan.

### 2. Apa yang sebenarnya dibuktikan oleh crop?

Median sisi panjang 302 objek adalah 269 piksel pada foto asli. Setelah skala sisi panjang foto diubah dari 4.000 ke 640, ukuran efektifnya sekitar 43,04 piksel. Pada cacat lokal, median turun dari 246,5 menjadi 39,44 piksel. Ini merupakan estimasi geometris dari anotasi.

Kontrol resolusi rendah menggunakan RGB dari tensor detektor sebelum ISO. Padding dibuang dan citra diproyeksikan kembali ke ukuran sumber agar koordinat crop, mask dan classifier tetap sama. Mengganti sumber crop saat inferensi menurunkan jumlah benar sebesar 33 objek dan Macro-F1 sebesar 10,57 poin, dengan interval untuk keunggulan sumber asli [+7,92, +14,68]. Classifier dilatih pada foto asli. Perubahan distribusi masukan dan hilangnya detail belum dapat dipisahkan.

| Kelompok | N | Tambahan benar dibanding TOP1 | Perubahan tingkat benar dalam poin persentase | Interval 95% |
|---|---:|---:|---:|---:|
| Semua kelas utama | 302 | +11,00 | +3,64 | +1,20 hingga +6,27 |
| Tiga cacat lokal | 70 | +1,67 | +2,38 | −2,28 hingga +8,07 |
| Sembilan kelas biji lainnya | 128 | +4,67 | +3,65 | −0,24 hingga +8,25 |
| Enam kelas kulit | 104 | +4,67 | +4,49 | +0,28 hingga +9,32 |

Pada perbandingan crop asli dan crop 640, hanya 2,33 dari 33 tambahan benar berasal dari tiga cacat lokal. Sekitar 22,33 berasal dari sembilan kelas biji lain dan 8,33 dari kelas kulit. Pembulatan dapat mengubah jumlah sebesar 0,01. Bukti kenaikan pada cacat lokal masih lemah. Pada biji berlubang lebih dari satu, rata-rata benar berubah dari 21 menjadi 20,33.

### 3. Manfaat mask, Haar, MASK2 dan ISO

Audit mengulang inferensi tanpa meredam latar crop. Mask detektor untuk segmentasi tetap dipakai. Pengujian menghasilkan kembali jumlah benar historis 284, 284, 281 dan Mask mAP18 rata-rata 88,04%. Pada setiap seed, seluruh 376 anotasi memiliki label prediksi dan status kecocokan yang sama dengan arsip lama. Selisih absolut skor terbesar 0,00000209. Pemeriksaan ini tidak membandingkan seluruh piksel atau identitas kotak duplikat. Rekaman per objek tersedia di comparison.csv dan comparison_seed_*.csv. Hasil lama tidak layak dijadikan bukti manfaat peredaman latar. Selisih Macro-F1 kondisi terkoreksi terhadap crop tanpa peredaman adalah −0,61 poin dengan interval [−1,88, +0,43]. Perbandingan ini belum menetapkan pemenang.

| Detektor 640 | Macro-F1 TOP1 | Mask mAP18 TOP1 | Macro-F1 LIN55 | Mask mAP18 LIN55 |
|---|---:|---:|---:|---:|
| RGB | 88,72% | 80,28% | 91,35% | 83,20% |
| Haar | 89,52% | 80,25% | — | — |
| RGB + MASK2 | 84,15% | 78,16% | — | — |
| T1_HAAR tanpa ISO | 85,80% | 80,55% | 92,18% | 88,02% |
| T1_HAAR dengan ISO | 88,70% | 83,62% | 91,94% | 87,58% |

Semua baris di atas memakai grid evaluasi mask rasio 2. Hasil RGB pada grid lain di laporan lama tidak boleh dicampur langsung. Bobot T1_HAAR sama di dua baris terakhir. ISO memperbaiki TOP1 pada checkpoint tersebut. Pada LIN55, hasil tanpa ISO sedikit lebih tinggi. Antara baris lain, riwayat pelatihan dan bobot berbeda. Pengaruh kausal setiap komponen perlu diperiksa melalui pelatihan berpasangan. Keuntungan klasifikasi ulang juga terlihat pada RGB. Peran khusus frekuensi-angular belum terkonfirmasi.

**Kontrol tambahan.** Mengubah ukuran inferensi RGB ke 1280 pada checkpoint 640 menghasilkan 109 objek benar dan Macro-F1 31,54%. Kegagalan transfer skala ini tidak menguji YOLO yang dilatih pada 1280. Grid mask juga berubah dalam jumlah piksel. Angka ini dikeluarkan dari pemeringkatan.

### 4. Generalisasi dan biaya

Audit ulang arsip historis Grup A sebelum koreksi mendapati 1.125 dari 1.160 objek utama memiliki pasangan pada TOP1. Di antaranya 744 salah kelas dan 381 benar. Sebanyak 35 objek luput. LIN55 mencapai rata-rata 668 benar. Arsip tidak mencatat kelas seluruh prediksi tanpa pasangan. Batas Macro-F1 historis adalah 29,88–30,15% dan 55,73–56,75%. Ini batas aritmetis dari alokasi prediksi yang belum diketahui. Grup A pernah dibuka sehingga evaluasi ulang bersifat retrospektif. Hasil ini tidak membuktikan kemampuan generalisasi sistem terkoreksi.

Pada CPU FP32 satu thread, median 12 pengulangan setelah dua pemanasan adalah 425,6 ms untuk T1_HAAR pada tensor 640 × 640 dan 110,4 ms untuk satu ROI. Empat ROI sekaligus membutuhkan 425,0 ms. Perkiraan THOP masing-masing 34,39 dan 8,93 GFLOPs untuk satu foto dan satu ROI. Jumlah parameter setelah fusi lapisan detektor sekitar 10,37 juta ditambah 27,84 juta untuk classifier. Pengukuran input sintetis ini hanya mencakup forward. Operasi fungsional mungkin tidak seluruhnya terhitung. Pembacaan foto, ISO, ekstraksi crop dan pascaproses belum masuk. Latensi GPU ujung ke ujung tetap perlu diukur.

## Protokol lanjutan yang disiapkan

1. Jalankan auditA pada checkpoint asli untuk Grup A, tanpa penyetelan ambang. Catat AP tanpa kelas, prediksi tanpa pasangan, Macro-F1 dan kelas lokal. Pisahkan hasil ini dari pemilihan model.
2. Lanjutkan pelatihan historis Fold C pada salinan terverifikasi. Status terakhir yang dibaca adalah epoch 37 dari maksimum 80. Kontrak memerlukan Tesla T4 dan PyTorch 2.14.1+cu130. Jika berbeda gunakan matrix untuk pelatihan baru. Jangan gabungkan hasil dua protokol.
3. Uji R0 dengan geometri relatif, R0_LOW dengan sumber 640 saat latih dan evaluasi, dan R0_RAW tanpa peredaman latar di kedua tahap. R1 meniadakan informasi geometri lewat vektor nol. R2 memakai bentuk mask. R3 menambah variasi ukuran serta degradasi detail. R4 menambah gangguan kotak dan batas mask sintetis. R5 opsional menambah konsistensi Jensen–Shannon dua tampilan. R4 belum menggunakan proposal nyata di luar fold pelatihan.
4. Latih pembanding YOLO26s-Seg 640, YOLO26s-Seg 1280, YOLO26l-Seg 640, Haar, RGB_MASK2 dan Haar_MASK2 pada seed 0, 1, 2. Matriks memakai maksimum 80 epoch detektor, patience 25 dan batch 4. ROI dilatih 25 epoch. Kunci kebijakan ISO dan konfigurasi ROI di validasi. Laporkan evaluasi A, B dan C terpisah beserta rerata setara antarkelompok. Periksa riwayat penggunaan tiap kelompok sebelum membuat klaim konfirmatori.
5. Tetapkan selisih Macro-F1 18 kelas sebagai hasil utama. Syarat usulan untuk mempertahankan dua tahap adalah rata-rata selisih positif terhadap single-stage terbaik yang dipilih melalui validasi, melampaui simpangan baku selisih antar-seed berpasangan, dan jumlah benar meningkat pada Grup A. Tampilkan per-fold, per-seed, kelas lokal dan biaya aktual. Klaim spesifik cacat lokal memerlukan bukti tersendiri. Tiga seed dan tiga grup tetap membatasi presisi.

## Berkas bukti dan reproduksi

Basis kode [3296fd4](https://github.com/ediprin/coffee-bean-detection/tree/3296fd4b7741790a06b2f078566b6f5270117b87) mencakup koreksi koordinat ROI. Laporan ini merujuk hasil eksekusi lokal dalam docs/evidence/hmr-fold-a-2026-12-19. Kontrak data mengacu ke [arsip metadata Auliya](https://zenodo.org/records/24346584). Metadata lengkap belum bisa diunduh pada sesi ini. Arsip B/C diverifikasi secara terpisah.

- runs.csv dan means.csv mencatat 30 hasil evaluasi, termasuk kondisi yang berbagi bobot. Satuan metrik pecahan berada pada rentang 0 hingga 1. Nama hm menunjukkan T1_HAAR tanpa ISO. Nama hm_iso menyatakan checkpoint yang sama dengan ISO.
- classes.csv, cm_*.csv dan berkas instances memuat AP, F1 dan rincian kelas. Pada matriks kebingungan baris mewakili GT, kolom mewakili prediksi dan indeks 21 berarti tidak ada pasangan.
- alignment.csv memisahkan hasil sebelum dan sesudah koreksi. bootstrap.csv memuat interval selisih Macro-F1. subgroups.csv memuat selisih proporsi benar. Berkas NPZ memuat statistik per gambar, urutan foto, matriks dan AP per kelas.
- historical_group_a.txt memakai audit aritmetis pada arsip lama. fold_c_progress.json mencatat status saat diperiksa. profile.json dan scale.csv mendokumentasikan biaya dan ukuran. sha256.json memuat identitas masukan.
- Untuk menghitung ulang interval dari paket tanpa data asli, gunakan perintah di bawah pada direktori akar sumber dengan Python 3.12, NumPy, pandas, SciPy, PyTorch 2.10 CPU, torchvision 0.25, OpenCV, Pillow, PyYAML dan Ultralytics 8.4.210.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools"
E=docs/evidence/hmr-fold-a-2026-12-19
python tools/hmr_subgroups.py "$E"
python -c 'from pathlib import Path; from hmr_describe import paired; import sys; d=Path(sys.argv[1]); paired(d,d)' "$E"
```

Untuk mengulang inferensi, sediakan di direktori kerja baru seluruh masukan yang tercantum dalam sha256.json serta verifyr.json, verifyh.json dan verifym.json dari paket. Tetapkan WORK ke lokasi absolut direktori tersebut. Bobot dan arsip foto lengkap tidak disertakan.

```bash
python tools/hmr_replay.py "$WORK"
python tools/hmr_capture.py "$WORK" hm_iso rgb haar mask2 hm rgb1280
python tools/hmr_score.py "$WORK" hm_iso rgb haar mask2 hm rgb1280
python tools/hmr_describe.py "$WORK"
python tools/hmr_compare.py "$WORK" "$WORK/report"
python tools/hmr_profile.py "$WORK"
```

Notebook HMR_Auliya_GPU.ipynb menyertakan kode untuk Colab. Mode awal resumeC mempertahankan direktori lama. Mode auditA memerlukan TEST=True. Mode matrix memakai daftar model, fold, seed dan kondisi ROI di sel pertama. Uji internal memerlukan hasil validasi yang cocok. Akses GPU, Drive dan arsip lengkap perlu tersedia di runtime. Tidak ada proses pelatihan GPU yang dimulai dalam sesi CPU ini.
