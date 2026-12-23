# Peran Haar, MASK2 dan klasifikasi ulang pada validasi Fold A

Pengujian 23 Desember 2026. Semua proposal berasal dari 119 foto validasi yang sama. Sebanyak 302 dari 376 objek termasuk 18 kelas utama. Data pengembangan B dan C pernah digunakan dalam analisis terdahulu. Tidak ada pengujian Grup A pada analisis ini.

## Hasil utama

| Sistem dengan YOLO26s-Seg HAAR_MASK2 | Macro-F1 18 | Benar / 302 | Lokal / 70 | Mask mAP50–95 18 |
| --- | ---: | ---: | ---: | ---: |
| Langsung | 85,80% | 260 | 57 | 80,55% |
| Semantik beku, warna dan lokal, skor tetap | 80,85% | 249 | 58 | 73,27% |
| Semantik beku, warna dan lokal, skor gabungan | 86,54% | 264 | 60 | 82,25% |
| ROI v2 dengan mask, skor tetap | 90,01% | 272,67 | 60,33 | 84,60% |
| ROI v2 dengan mask, skor gabungan | 92,18% | 282,67 | 63,00 | 88,02% |
| ROI v2 tanpa peredaman saat inferensi, skor gabungan | 92,26% | 282,67 | 62,67 | 88,08% |

ROI v2 memakai ConvNeXt-Tiny yang dilatih pada kopi dengan mask, ciri geometri relatif dan focal loss. Tiga seed pengklasifikasi memakai satu checkpoint detektor. Keuntungan fusi dengan mask terhadap YOLO langsung adalah 6,38 poin Macro-F1 dengan rentang pembobotan blok 95% dari +3,47 hingga +13,19 poin. Rerata klasifikasi yang berubah menjadi benar adalah 28 dan yang semula benar menjadi salah adalah 5,33. Kenaikan keseluruhan mencakup efek perubahan skor. Skor tetap mengisolasi perubahan label dan memberi kenaikan 4,21 poin.

Penambahan 52 ciri lokal di atas semantik beku dan warna pada fusi mengoreksi tiga keputusan sekaligus memunculkan tiga kesalahan baru. Selisih Macro-F1 +0,60 poin, rentang −1,16 hingga +2,34. Perbandingan dua pengklasifikasi berbeda dalam pelatihan, masukan dan struktur. Hasil ini tidak mengisolasi efek fine-tuning. Manfaat menambahkan ciri lokal langsung ke ROI v2 belum diukur.

## Fungsi mask dan Haar

Pada 297 objek bersama, rata-rata IoU mask RGB, Haar, RGB_MASK2 dan HAAR_MASK2 masing-masing 93,91%, 94,09%, 94,92% dan 95,26%. Dibanding Haar saja, MASK2 menambah 1,17 poin. Dibanding RGB_MASK2, Haar menambah 0,34 poin. Pada ROI v2 fusi dengan bobot yang sama, peredaman latar saat inferensi mengubah Macro-F1 −0,08 poin dengan rentang −1,20 hingga +0,85. Hal ini memisahkan kualitas mask sebagai keluaran sistem dan manfaat penggunaan mask untuk klasifikasi.

## Batas keputusan

Kandidat utama untuk uji berikut adalah HAAR_MASK2 dan ROI v2 dengan fusi 45% skor YOLO serta 55% probabilitas pengklasifikasi. ROI v2 belum diuji silang pada ketiga detektor lainnya dalam studi ini. Haar langsung memberi Macro-F1 89,52%, sehingga selisih dengan sistem terlatih 2,66 poin. Kontrol HAAR_MASK2 dengan agnostic_nms=False memiliki AP-18 90,51% namun 64 prediksi tanpa pasangan pada ambang 0,25. Bandingkan AP dan Macro-F1 dengan pengaturan terkontrol.

Pada 185 objek tanpa pasangan pola latih yang ditemukan, HAAR_MASK2 langsung memberi 144 benar dan ROI v2 fusi dengan mask memberi 165, 166 dan 166 benar. Kesamaan pola tidak mengidentifikasi spesimen secara pasti. Pemilihan checkpoint ROI v2 menggunakan validasi yang sama. Bukti ini mendukung pemilihan kandidat untuk replikasi lintas seed detektor dan kelompok independen.

Sumber angka ada dalam metrics.csv, contrasts.csv, control.csv, geometry_summary.csv, roi_mean.csv, roi_seeds.csv dan roi_contrasts.csv di folder results paket replikasi.
