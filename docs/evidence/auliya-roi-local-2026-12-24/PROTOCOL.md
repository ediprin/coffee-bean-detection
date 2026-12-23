# Apakah kontras lokal menambah informasi pada pengklasifikasi ROI v2?

Rancangan eksploratif 24 Desember 2026. Hasil detektor, geometri dan ROI v2 sebelumnya sudah diketahui. Analisis [integrasi](../../AULIYA_INTEGRASI_HASIL_2026-12-23.md) mengukur tambahan kontras pada fitur model pralatih umum. Di sini masukan semantik berasal dari ConvNeXt-Tiny ROI v2 yang sudah dilatih untuk kopi. Hasil pembesaran inferensi 1280 tidak dipakai untuk memilih konfigurasi. Tidak ada pemilihan model berdasarkan data A.

## Data dan pembanding

Pertahankan keluaran YOLO26s-Seg T1_HAAR dengan MASK2, ISO, 640, NMS lintas kelas dari [paket geometry](../auliya-hmr-2026-12-23/README.md). Gunakan 2.130 objek latih B+C yang terpisah dari 119 foto validasi B+C dan 1.351 foto A. Semua masukan 224 × 224 mengikuti piksel RGB dari potongan resolusi asli dengan peredaman latar ROI v2. Gunakan kotak anotasi saat melatih, lalu kandidat prediksi yang sama persis saat evaluasi. Cocokkan sidik piksel dan urutan dengan arsip fitur 768 dimensi dari tiga seed ROI. Pertahankan 21 keluaran. Satu detektor digunakan bersama.

Gunakan ekstraktor hmr_local_features yang sama dengan studi sebelumnya. Ambil 17 statistik kontras dasar (awalan i_) dan 35 statistik sebaran atau arah (d_) pada radius 5, 9, 15 dan 23 piksel. Standardisasi setiap kolom dari rerata dan simpangan baku populasi data latih dengan batas minimum 10⁻⁶ lalu potong ke ±5. Jangan tambahkan fitur warna atau ukuran baru. Keempat perlakuan selalu memakai 52 kolom.

- ZERO menggunakan nol untuk semua kolom.
- BASIC mempertahankan 17 fitur dasar dan mengisi sisanya dengan nol.
- LOCAL memakai seluruh 52 fitur.
- SHUFFLE mengacak satu vektor lengkap antarobjek secara terpisah dalam setiap partisi. Gunakan satu permutasi deterministik per seed dan partisi. Ini kontrol negatif deskriptif. Jangan menyimpulkan nilai p darinya.

## Intervensi

Tambahkan ZW pada 21 logit kepala ROI sebelum softmax, W berukuran 52 × 21, tanpa bias dan berawal dari nol. Uji utama membekukan encoder dan seluruh kepala asli termasuk cabang geometri. Hanya W yang dilatih. Acuan ZERO harus mereproduksi prediksi asli. Pada uji sensitivitas, bekukan encoder lalu latih ulang kepala REL bersama W dari awal. Pertahankan arsitektur, masukan geometri dan pasangan inisialisasi studi geometri. Verifikasi ZERO terhadap hasil REL terdahulu.

Gunakan label latih dan bobot kelas studi geometri, focal loss dengan gamma 1,5 dan penghalusan 0,03. Pakai 25 epoch, AdamW, laju belajar 0,0002 dengan kosinus sampai 0,000001, weight decay 0,02 dan batch 32. Pasangkan minibatch dan pengacakan dropout antarkondisi di setiap seed. Evaluasi epoch akhir saja. Tanpa kalibrasi baru atau pencarian ukuran langkah.

## Evaluasi dan keputusan

Kontras utama adalah LOCAL dikurangi ZERO pada kepala asli dan fusi 45% YOLO + 55% ROI. Bandingkan juga BASIC dengan ZERO, LOCAL dengan BASIC, SHUFFLE dengan ZERO dan LOCAL dengan SHUFFLE. Ulangi dengan skor ROI penuh. Kedua aturan mengubah kandidat mulai skor 0,05. Pertahankan skor operasi 0,25 dan IoU kotak 0,50. Hitung Macro-F1 18 kelas utama dan jumlah benar atas semua objek utama sebagai ukuran utama. Laporkan F1 dua kelas lubang, F1 tiga kelas lokal, kelas normal, mask mAP50–95, perbaikan dan kesalahan baru. Jangan mencampur acuan kepala terlatih dengan acuan hasil pelatihan ulang.

Gunakan 5.000 pembobotan eksponensial berpasangan pada 71 blok B+C dan 1.351 foto A untuk rentang perubahan F1. Hitung metrik pada masing-masing seed lalu ambil rerata. Deskripsikan kenaikan konsisten hanya bila kedua ukuran utama membaik pada kedua kelompok dan arah Macro-F1 sejalan pada tiga seed per kelompok. Laporkan lebar rentang dan perubahan per kelas terlepas dari kesimpulan. Pergantian BASIC ke LOCAL mengubah beberapa statistik sekaligus sehingga tidak mengisolasi filter frekuensi-angular. Pengujian ini tidak menilai pelatihan bersama seluruh encoder atau manfaat semua kemungkinan metode kontras.
