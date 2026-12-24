# Pengujian generalisasi Auliya lintas kelompok akuisisi

Rancangan 24 Desember 2026, sesudah [audit Fold A dan resolusi](../auliya-1280-2026-12-24/README.md). Ini evaluasi eksploratif karena hasil sebelumnya sudah dilihat. Hasil klasifikasi objek dan hasil deteksi harus dilaporkan terpisah. Jangan memilih metode, seed, bobot fusi atau ambang berdasarkan kelompok uji.

## Pembagian yang dipertahankan

Gunakan metadata versi 2 *Annotated Robusta Coffee Bean Defect Dataset for Instance Segmentation* dari arsip proyek, manifest v4, sembilan daftar resmi dan taxonomy/label_mapping.csv. Versi 1 berisi salinan augmentasi. Daftar versi 2 memakai foto asli. Arsip versi 2 mencatat pemakaian ulang tanah, batu dan ranting. Pertahankan 21 keluaran aktif dan laporkan kelas 0–17 sebagai ukuran utama, termasuk biji normal. Laporkan pula seluruh 21 kelas sebagai pelengkap.

| Fold | Pengembangan | Foto latih | Foto validasi | Kelompok uji | Foto uji |
|---|---|---:|---:|---|---:|
| A | B dan C | 676 | 119 | A (V1, V2) | 1.351 |
| B | A dan C | 1.506 | 265 | B (V3, V4) | 375 |
| C | A dan B | 1.468 | 258 | C (V5) | 420 |

Periksa keanggotaan, sidik foto dan label, dukungan 21 kelas dan rotasi uji tepat sekali. Validasi mengikuti pembagian internal resmi pada tingkat foto. Cek juga blok kemiripan visual B dan C dari paket geometry. Blok tidak membuktikan identitas fisik. Tidak boleh berasumsi setiap foto independen. Seluruh hasil diasosiasikan dengan fold asal. Inisialisasi dari checkpoint kopi fold lain dilarang karena dapat mengekspos kelompok uji.

## Eksperimen yang bisa dijalankan di CPU

Tujuannya menyaring dua jenis augmentasi dengan biaya pelatihan setara dan tanpa pencampuran kualitas detektor. Pakai RGB asli, kotak dan poligon anotasi, margin konteks 0,14, pelemahan latar 0,35 dan kanvas 224 piksel sesuai jalur ROI v2. Bekukan ConvNeXt-Tiny ImageNet1K V1 generik. Tidak memakai fitur dari checkpoint yang pernah belajar kopi pada fold lain. Ekstraksi fitur statis per objek boleh dilakukan sekali sebelum pemisahan, tanpa penyesuaian statistik antarobjek atau label. Latih kepala linear 768 ke 21 terpisah per fold dan seed.

- NATIVE memakai potongan 224 asli pada setiap epoch.
- SCALE mengganti separuh paparan setiap objek secara berpasangan dengan potongan yang dikecilkan ke 160 menggunakan interpolasi area, lalu dipusatkan pada kanvas 224 bernilai RGB 114. Ukuran ini pendekatan sederhana untuk menguji perubahan ukuran tampak. Padding turut berubah.
- LOW memakai hasil pengecilan 160 yang sama lalu memperbesarnya kembali ke 224 dengan interpolasi linear. Perbandingan dengan SCALE membantu memeriksa efek perubahan ukuran dan padding setelah kehilangan detail. Ini simulasi pada tingkat potongan, terpisah dari pengubahan ukuran foto penuh sebelum deteksi.

Gunakan seed 0, 1, 2, 24 epoch tanpa pemilihan checkpoint, batch 64, AdamW laju belajar 0,001 dan weight decay 0,01. Masukan adalah keluaran LayerNorm pralatih. Cross-entropy menggunakan bobot akar kebalikan frekuensi berdasarkan kelas latih saja. Pasangkan inisialisasi dan urutan objek. Dalam setiap dua epoch, tepat satu paparan per objek diubah untuk kedua perlakuan. Uji pada NATIVE sebagai ukuran utama. Uji pada SCALE dan LOW sebagai diagnosis ketahanan terhadap transformasi yang cocok dengan augmentasi. Hasil pada gangguan sintetis tidak cukup untuk menyatakan peningkatan generalisasi alami.

Laporkan Macro-F1 kelas 0–17, jumlah benar, F1 tiga cacat lokal, dua jenis lubang, normal, hasil per kelas, seed, variasi dan rerata tiga fold berbobot sama. F1 utama tetap memperhitungkan positif palsu dari kelas tambahan. Selisih dihitung berpasangan antarperlakuan pada seed yang sama. Prioritaskan SCALE terhadap NATIVE. LOW terhadap NATIVE dan SCALE terhadap LOW adalah kontrol tambahan. Sebut kenaikan konsisten hanya jika rerata Macro-F1 dan jumlah benar membaik di ketiga fold pada masukan asli, dengan arah Macro-F1 positif pada setidaknya dua dari tiga seed di setiap fold. Bila tidak tercapai, pertahankan acuan. Tampilkan semua hasil tanpa memilih kombinasi terbaik.

Untuk pemeriksaan terpisah pada deteksi, bila tersedia gunakan kandidat nyata T1_HAAR 640 ISO pada Fold A. Verifikasi sidik potongan, prediksi 640 dan urutan sebelum dipakai. Pertahankan kotak dan mask. Periksa label ROI dengan kepercayaan detektor tetap, peluang ROI penuh dan fusi 45/55. Pertahankan ambang kandidat ROI 0,05, ambang operasi 0,25 dan IoU kotak 0,50. Jangan memakai detektor Fold A untuk menguji B dan C.

## Konfirmasi deteksi dengan GPU

Latih ulang YOLO26s-Seg Haar MASK2 dari inisialisasi umum dengan jadwal sama di setiap fold untuk seed detektor 0, 1, 2. Jadwal acuan adalah [T1_HAAR](../auliya-1280-2026-12-24/seed_audit.json), tanpa ISO saat pelatihan dan dengan ISO saat inferensi. Latih ulang ConvNeXt-Tiny ROI v2 pada data pengembangan fold yang sesuai. Gunakan checkpoint dengan validasi internal saja. Pertahankan kebijakan skor ROI penuh sebagai kandidat dan fusi 45/55 sebagai pembanding. Laporkan prediksi langsung, kontrol label dengan skor tetap, perubahan skor akhir, kesalahan, objek terlewat, prediksi tambahan, Macro-F1 dan mask mAP50–95. Laporkan seed pengklasifikasi dan detektor secara terpisah. Perbandingan terhadap RGB, detektor lebih besar dan pelatihan resolusi tinggi memerlukan pengukuran tersendiri. Tidak menggunakan jadwal khusus Fold C pada satu fold saja. Konfirmasi di luar kelompok yang sudah diperiksa tetap memerlukan data baru.
