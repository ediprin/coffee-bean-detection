# Audit lanjutan tentang asal keputusan kelas

Penilaian peringkat pada kotak tetap menunjukkan bahwa klasifikasi ConvNeXt tanpa campuran menemukan kelas yang benar lebih sering pada Grup A. Pada B+C kecenderungannya berlawanan. Hasil pilot ini diketahui sebelum audit lanjutan. Karena itu audit disebut eksploratif. Tidak ada model atau parameter baru yang dipilih untuk menggantikan acuan.

Evaluasi ulang kedua sumber label dengan 21 kelas aktif. Acuan memakai lin_55, yaitu 45% skor YOLO dan 55% peluang ConvNeXt. Pembanding memakai 100% peluang ConvNeXt sebagaimana konfigurasi orig_100 pada arsip validasi 19 Desember. Periksa keduanya dengan dua kebijakan skor.

1. Pakai skor kelas akhir untuk urutan dan ambang. Hanya kandidat dengan skor detektor minimal 0,05 diklasifikasi ulang. Pertahankan proposal yang skornya lebih rendah sebagaimana pada acuan.
2. Pertahankan skor kepercayaan awal YOLO dan ganti hanya kelasnya sehingga pasangan kotak dan prediksi tambahan tidak berubah.

Bandingkan angka lengkap pada validasi B+C dan Grup A di bawah pengaturan ISO yang identik. Ukur perubahan Macro-F1, mask mAP, jumlah benar dari semua objek, jumlah tanpa pasangan dan risiko terhadap kelas normal. Periksa seluruh seed dan gunakan kembali pengukuran kelas asli dari Grup A untuk memvalidasi dasar pemeringkatan. Sertakan rentang pembobotan foto sebagai diagnosis deskriptif. Jangan menggunakan Grup A untuk mencari bobot campuran optimal.

## Pemeriksaan tambahan pada kelas normal

Proporsi benar biji normal rendah pada hasil terdahulu. Gunakan hanya objek biji yang memiliki pasangan kotak pada YOLO awal. Ukur AUC ROC skor kelas normal terhadap 11 jenis cacat biji serta untuk setiap jenis cacat secara terpisah. Pertahankan semua 21 skor untuk peringkat multikelas. AUC membandingkan objek berbeda dengan skor dari kelas yang sama. Peringkat multikelas membandingkan kelas berbeda di dalam objek yang sama. Jangan memilih ambang berdasarkan Grup A. Pemeriksaan jenis ini belum menguji sortir fisik dan tidak otomatis menghasilkan perbaikan pada model.

## Uji eksploratif keputusan normal secara terpisah

Temuan peringkat normal tinggi tetapi recall kelas rendah memotivasi satu pemeriksaan tambahan. Ini bukan analisis konfirmatori. Tentukan terlebih dahulu satu pengklasifikasi biner per encoder. Latih hanya dari 2.130 anotasi latih B+C dengan objek normal sebagai positif dan semua 20 kelas lain sebagai negatif. Gunakan fitur visual 768 dimensi yang dinormalisasi ke norma L2 satu, regresi logistik dengan regularisasi L2, C=1, intersep, bobot seimbang, LBFGS, toleransi 1e-7 dan maksimum 1.000 iterasi. Tetapkan ambang 0,50 tanpa kalibrasi pada validasi atau A.

Gunakan skor detektor tetap dalam kedua kondisi untuk mengisolasi penggantian label. Bandingkan label ROI v2 dengan label dari keputusan biner normal jika positif dan argmax ROI v2 di antara 20 kelas sisanya jika negatif. Lakukan keputusan pada semua kandidat, termasuk prediksi tanpa anotasi dan kelas kulit atau benda asing. Jangan gunakan label acuan untuk memilih jalur. Laporkan perolehan serta kerugian, termasuk berapa biji cacat salah disebut normal, semua positif palsu kelas normal, Macro-F1 dan jumlah benar. Jangan mengubah ambang bila hasil mengecewakan.
