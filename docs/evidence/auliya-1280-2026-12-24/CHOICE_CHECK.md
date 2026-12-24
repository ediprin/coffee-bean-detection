# Kontrol pemilihan label dari dua resolusi

Analisis eksploratif tambahan tanggal 24 Desember 2026. Semua metrik agregat, hasil per pasangan serta variasi V1 dan V2 sudah diketahui saat pemeriksaan ini dirancang. Jumlah benar maksimum jika setiap anotasi boleh mengambil satu dari dua keputusan langsung dapat diturunkan dari tabel sebelumnya. Pemeriksaan ini mendokumentasikan asal tambahan keputusan benar pada setiap objek dan kontribusi penggantian label dengan skor detektor tetap.

## Pertanyaan

Jika setiap objek boleh mengambil label teratas yang benar dari YOLO 640 atau YOLO 1280 ketika tersedia, berapa jumlah benar yang sudah tercakup? Apakah ROI masih memperbaiki objek di luar cakupan itu ketika skor, kotak dan pasangan YOLO 640 dipertahankan?

## Aturan

1. Ambil hasil yang telah dipasangkan pada ambang skor 0,25 dan IoU kotak 0,50. Setiap objek benar untuk pemilih ideal bila salah satu dari dua label cocok dengan anotasi. Prediksi tanpa pasangan selalu salah. Jangan menggabungkan kotak, mengulangi pencocokan, mengambil label kedua atau mengubah ambang.
2. Gunakan kelas acuan 0–17 dan semua 21 keluaran. Cocokkan foto dan posisi pada urutan validator 640. Gunakan kolom order640 untuk memetakan hasil terdahulu ke urutan anotasi asli. Periksa ulang label native, fusi dan ROI untuk tiga seed.
3. Bandingkan seluruh objek dan himpunan objek dengan pasangan pada kedua resolusi secara terpisah. Untuk yang kedua, gunakan terutama ROI dengan skor asli YOLO 640. Perubahan benar pada kontrol ini hanya berasal dari penggantian label. Sertakan fusi 45/55, hasil ketika skor juga diperbarui, per kelompok, per kelas, dua jenis lubang, tiga cacat lokal dan biji normal.
4. Hitung objek yang menjadi benar ketika kedua label langsung salah, objek benar yang hilang terhadap pemilih ideal, selisih bersih setiap seed dan perbaikan yang konsisten di ketiga seed. Untuk keseluruhan dan himpunan bersama, laporkan selisih proporsi benar dalam poin persentase dengan rentang deskriptif dari 5.000 pembobotan eksponensial berpasangan pada 71 blok B+C dan 1.351 foto A. Pertahankan perbedaan ukuran kelompok. Jangan memilih aturan dengan hasil Grup A.

Pemilih ini membutuhkan kebenaran acuan. Nilainya hanya membatasi jumlah klasifikasi benar dari memilih satu dari dua label langsung yang sudah dipasangkan per anotasi. Angka itu tidak membatasi Macro-F1, AP, pemilihan ulang kandidat, penggabungan probabilitas, pelatihan pada ukuran berbeda atau arsitektur lain. Tidak ada pernyataan tentang batas semua metode satu tahap.
