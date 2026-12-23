# Pengaruh klasifikasi ulang objek pada deteksi cacat kopi

## Kesimpulan

Komponen dengan dukungan paling konsisten adalah klasifikasi ulang per objek dan fusi skor. Pada 1.160 objek utama Grup A, mengganti kelas dengan hasil fusi sambil mempertahankan skor dan pasangan kotak asli menaikkan rata-rata jumlah benar dari 381 menjadi 648. Menggunakan skor fusi untuk pemeringkatan dan ambang meningkatkan jumlah itu menjadi 660. Dari 279 tambahan bersih, 267 terlihat pada kontrol label. Urutan penggantian yang berbeda dapat menghasilkan pembagian efek yang berbeda.

## Grup A setelah pemetaan ulang ROI

Pengukuran ini mengulang kondisi STAGE1_TOP1 dengan T1_HAAR, ISO dan agnostic_nms=True pada 1.351 foto dari uji yang telah dibuka 17 Desember. Tidak satu pun keputusan dasar berbeda pada 1.352 anotasi. Pada 18 kelas utama, 1.125 dari 1.160 objek ditemukan. Ada 744 objek salah kelas dan 35 terlewat. Perhitungan ini memisahkan prediksi tanpa pasangan. Pada semua 21 kelas, AP mask saat label dilebur adalah 83,10% dan mAP mask per kelas 18,06%. Definisi rata-ratanya berbeda.

| Pengukuran 18 kelas | Benar | Macro-F1 | Mask mAP50–95 |
| --- | ---: | ---: | ---: |
| YOLO langsung | 381 | 30,07% | 17,95% |
| Label fusi dengan skor YOLO | 648 | 54,93% | 36,57% |
| Fusi 45/55 rerata tiga seed | 660 | 55,76% | 42,70% |
| Ensemble tiga seed sebelum fusi | 650 | 54,65% | 42,61% |

Hasil utama sebelumnya 668 benar dan mAP mask 43,26%. Gunakan 660 dan 42,70% untuk evaluasi ulang ini. Kedua pelaksanaan berbeda waktu dan lingkungan sehingga penurunan delapan objek tidak dapat seluruhnya dikaitkan dengan perbaikan koordinat.

Jumlah benar pada tiga seed pengklasifikasi adalah 666, 656 dan 658. Ketiga seed memperbaiki 211 objek yang sama dan gagal pada 395 objek yang sama. Sebanyak 4 dari 395 objek itu semula benar. Rata-rata objek salah kelas yang masih ditemukan adalah 474. Jumlah prediksi tanpa pasangan untuk seluruh kelas bertambah dari 10 menjadi 21,33.

## Generalisasi dan risiko salah sortir

Dengan model dan filter ISO yang sama, Macro-F1 validasi B+C adalah 91,94%, atau 36,18 poin di atas Grup A. Pada V1 dan V2 yang sama-sama mencakup 18 kelas, proporsi benar setelah fusi mencapai 65,61% dan 42,26%. Median panjang sisi terbesar kotak acuan saat skala foto dinormalisasi ke 640 adalah 43,68 dan 28,80 piksel. Hasil ini menunjukkan hubungan deskriptif. Belum ada intervensi yang mengisolasi ukuran, kondisi pemotretan atau efek fitur geometri relatif.

F1 meningkat pada 17 dari 18 kelas utama. Rata-rata F1 biji normal hanya 17,34%. Hanya 5, 10 dan 4 dari 63 biji normal yang benar untuk seed 0, 1 dan 2. Rata-rata 17 biji normal diberi label satu lubang. Pada dua kelas berlubang, jumlah benar naik dari 35 ke 64 dari 129. Pada tiga kelas cacat lokal, jumlah benar naik dari 57 ke 117,33 dari 194. Bukti ini belum memadai untuk pemakaian otomatis tanpa pemeriksaan.

## Uji silang validasi B+C tanpa ISO

Pada keempat detektor dan tiga seed pengklasifikasi, seluruh 12 pasangan fusi dengan peredaman latar memperbaiki kedua metrik utama. Pengaturan Haar dengan ROI menghasilkan rerata Macro-F1 93,33% dan mask mAP 85,04%. Haar + MASK2 dengan ROI memberi 92,18% dan 88,02%. Selisih Macro-F1 sebesar −1,15 poin memiliki rentang pembobotan 95% dari −4,75 sampai +1,24. Perubahan mask mAP +2,98 poin positif pada ketiga seed. Hasil ini mendukung peran MASK2 untuk segmentasi. Perubahan peredaman latar sendiri menggeser rerata Macro-F1 kurang dari 0,25 poin pada setiap detektor.

## Batas dan prioritas

Semua checkpoint detektor memakai seed 0. Seed pengklasifikasi bukan pengulangan pelatihan detektor. Validasi B+C dipakai untuk pemilihan checkpoint. Data Grup A telah dipakai dalam penelitian sebelumnya. Pengujian silang empat detektor hanya dilakukan pada validasi. Belum ada pembanding terkontrol setara dengan YOLO26l atau pelatihan 1280, atau bukti kontribusi mandiri kontras lokal tambahan dan pembobotan angular pada ROI v2. Prioritaskan pengulangan seed detektor dan ablasi ciri geometri dengan validasi berkelompok, lalu evaluasi pada kelompok baru yang belum dipakai untuk pemilihan model. Pantau proporsi biji normal yang salah disebut cacat.

Sumber perhitungan tersedia pada results/group_a.csv, group_a_mean.csv, group_a_agreement.csv, group_a_errors.csv, group_a_subgroups.csv, bc_iso.csv, size.csv, means.csv dan contrasts.csv. Penghitungan per kelas dan perbandingan antar-seed merupakan diagnosis deskriptif. Lihat README.md untuk pemutaran ulang tanpa citra.
