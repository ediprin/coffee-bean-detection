# Geometri, resolusi dan asal skor kelas pada ROI v2

Studi eksploratif tanggal 23 Desember 2026. Rancangan dan pengembangan audit dicatat dalam AULIYA_GEOMETRI_PROTOKOL_2026-12-23.md serta AULIYA_GEOMETRI_AUDIT_FUSI_2026-12-23.md. Grup A telah dilihat, termasuk pada studi sebelumnya. Temuan ini dapat memotivasi konfirmasi pada data lain.

## Geometri eksplisit

Semua hasil memakai satu YOLO26s-Seg T1_HAAR dengan MASK2, ISO, sisi 640, NMS lintas kelas, dan tiga seed ConvNeXt-Tiny ROI v2. Perubahan geometri pada pengklasifikasi asli dengan piksel tetap tidak mengubah label teratas ROI pada 382 kandidat B+C atau 1.386 kandidat A per seed. Pada Grup A, sesudah fusi, skala 1,5 mengubah dua keputusan dari 3 × 1.160 pengamatan dan pengacakan mengubah satu. Kontrol skala 2/3 dan rerata latih mempertahankan semuanya.

Pada 2.130 objek dari 676 foto latih B+C, lima kepala baru per encoder telah dilatih dengan fitur visual beku, 25 epoch, inisialisasi yang sama dalam tiap seed, urutan minibatch yang sama, dan status pengacak dropout yang cocok. Lima himpunan bobot akhir berbeda dalam setiap seed. Varian asli, konstan, rasio aspek, skala acak dan pengacakan vektor memberi jumlah benar yang sama dalam tiap seed.

| Perlakuan | Benar B+C per seed | F1 B+C | Benar A per seed | F1 A |
|---|---|---|---|---|
| REL | 280, 282, 283 | 92,159% | 590, 586, 602 | 50,356% |
| CONST | 280, 282, 283 | 92,159% | 590, 586, 602 | 50,359% |

Pada A, CONST mengubah tiga label ROI dari 4.158 keputusan kandidat dan satu keputusan akhir pada 3.480 pengamatan utama. Tidak ada objek benar yang menjadi salah atau sebaliknya. Selisih rerata Macro-F1 adalah +0,0024 poin, dengan rentang antar-seed −0,0106 sampai +0,0179. Nilai F1 masih dapat berubah karena kelas tujuan yang salah atau prediksi tambahan. Hasil ini menyangkut informasi geometri eksplisit pada encoder terlatih. Pengaruh pembelajaran encoder sejak awal masih belum diukur.

## Asal skor kelas pada pengklasifikasi asli

| Data | Aturan | Benar | Macro-F1 | Mask mAP50–95 |
|---|---|---|---|---|
| Validasi B+C | YOLO | 270/302 | 88,70% | 83,62% |
| Validasi B+C | Fusi 45/55 | 281/302 | 91,94% | 87,58% |
| Validasi B+C | ROI | 274/302 | 89,63% | 85,76% |
| Grup A | YOLO | 381/1.160 | 30,07% | 17,95% |
| Grup A | Fusi 45/55 | 660/1.160 | 55,76% | 42,70% |
| Grup A | ROI | 727/1.160 | 61,27% | 46,11% |

Label dan skor akhir untuk kandidat yang skornya minimal 0,05 menggunakan fusi 45% YOLO dan 55% ROI atau peluang ROI sepenuhnya. Kotak dan mask bersumber dari detektor yang sama. Ketika kepercayaan YOLO dipertahankan dan hanya label yang diganti, F1 pada A tetap naik dari 54,93% ke 60,73%. Pada 1.125 anotasi utama yang dipasangkan oleh YOLO, mengganti fusi dengan ROI menaikkan jumlah benar dari 648 menjadi 713,67. Nilai pecahan menunjukkan rerata tiga seed.

Selisih F1 yang juga memperbarui skor di A adalah +5,51 poin dengan rentang deskriptif dari +3,83 hingga +7,27. Pada validasi B+C selisihnya −2,31 dengan rentang −5,42 hingga +0,63. Gunakan 5.000 pembobotan eksponensial berpasangan menurut 71 blok B+C dan 1.351 foto A. Pengulangan seed ROI menggunakan foto yang sama.

## Risiko pada cacat lokal dan biji normal

Pada A, F1 meningkat di 13 dari 18 kelas ketika memakai ROI sebagai sumber skor. Untuk dua kelas berlubang, jumlah benar berubah dari 64 menjadi 69 dari 129, sedangkan Macro-F1 turun dari 51,92% ke 50,83%. Dari 65 biji berlubang satu, rata-rata yang dilabeli lebih dari satu berubah dari 17,33 ke 31. Untuk semua tiga cacat lokal Macro-F1 bergerak dari 63,28% ke 63,67%. Periksa diagnostics/transitions.csv dan diagnostics/by_class.csv. Rincian ini merupakan pemeriksaan setelah melihat hasil agregat.

Biji normal yang dikenali dengan benar hanya 13/63 dengan ROI dan 6,33/63 dengan fusi. Pada data dengan skor YOLO tetap, uji tambahan berupa regresi logistik biner pada fitur dari B+C memberi perubahan −2, −1, +6 objek benar seluruh kelas utama A per seed terhadap label ROI. Keputusan biner ini tidak diprioritaskan.

## Bukti pembanding dan keputusan

Kontrol arsip 19 Desember untuk B+C dengan fusi yang sama memberi F1 91,94% pada potongan asli dan 81,37% sesudah resize 640. Perbedaan dua kelas lubang sebesar −2,29 poin mempunyai rentang pembobotan yang melewati nol. Pencocokan V1 dan V2 di A dalam kelas yang sama dengan batas rasio sisi 1,10 hanya memberi 28 pasangan dari sembilan kelas. Penyebab perbedaan antarkondisi belum dapat disimpulkan.

Pertahankan klasifikasi ulang dari RGB asli sebagai kandidat metode. Bekukan aturan dan uji detektor beberapa seed serta pembanding resolusi lebih tinggi pada kelompok baru. Studi ini belum mengisolasi kontribusi Haar, MASK2, ISO, atau cabang khusus kontras lokal. Sumber numerik dalam paket replikasi meliputi results/metrics.csv, results/parameter_checks.csv, results/fusion_means.csv, results/contrasts.csv, results/total_flips.csv, results/binary_summary.csv dan diagnostics/subsets_means.csv.
