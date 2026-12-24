# Apakah perubahan skala membantu mengenali cacat kopi pada kelompok foto lain?

**Keputusan 24 Desember 2026. Pertahankan YOLO26s-Seg Haar MASK2 dan klasifikasi ulang ConvNeXt-Tiny ROI v2 sebagai kandidat untuk dikonfirmasi.** Pada Fold A, mengganti label pada kandidat yang sama sudah memulihkan sebagian besar kenaikan jumlah benar. Augmentasi pengecilan potongan belum memenuhi syarat untuk ditambahkan ke metode. Konfirmasi detektor pada B dan C masih terbuka.

[Protokol sebelum pelatihan](https://github.com/ediprin/coffee-bean-detection/commit/a8459b38d56d2458ba913824fb13d32a4b0d276a) · [Replikasi](REPRODUCE.md) · [Sumber data](source/README.md) · [Hasil deteksi A](detection/means.csv) · [Keputusan tiga fold](results/decision.json)

## Bukti dari kandidat YOLO yang sama

Pengujian ini memakai ulang satu detektor T1_HAAR pada 640 dengan ISO saat inferensi di Fold A. Terdapat 1.386 potongan kandidat dari 1.351 foto dan 1.160 anotasi kelas utama. Angka ROI adalah rerata tiga seed pengklasifikasi. Skor, urutan, geometri dan sidik potongan diperiksa terhadap arsip sebelumnya. Kotak dan mask awal sama. Ambang operasi 0,25 dan IoU kotak 0,50 digunakan untuk menghitung jumlah benar dan Macro-F1.

| Keputusan kelas di Fold A | Benar dari 1.160 | Terlewat | Macro-F1 18 | Mask mAP50–95 18 |
|---|---:|---:|---:|---:|
| YOLO langsung | 381,00 | 35,00 | 30,07% | 17,95% |
| ROI v2 hanya mengganti label, skor YOLO tetap | 713,67 | 35,00 | 60,73% | 41,53% |
| ROI v2 dengan fusi YOLO 45% dan ROI 55% | 660,00 | 26,00 | 55,76% | 42,70% |
| ROI v2 untuk label dan skor | 727,00 | 14,00 | 61,27% | 46,11% |
| Kepala linear NATIVE untuk label dan skor | 564,67 | 49,00 | 47,52% | 30,52% |
| Kepala linear SCALE untuk label dan skor | 569,67 | 40,00 | 47,17% | 30,64% |
| Kepala linear LOW untuk label dan skor | 563,67 | 53,67 | 47,64% | 30,79% |

Penggantian label saja memperbaiki rata-rata 396,67 kesalahan dan merusak 64 jawaban benar. Selisih bersihnya +332,67 objek. Memakai skor ROI juga memberi tambahan bersih 13,33 objek dibanding kontrol label saja. Dengan urutan kontrol ini, **96,15% dari kenaikan bersih 346 jawaban benar sudah terlihat saat hanya label diganti**. Persentase tersebut tidak menguraikan mekanisme kausal atau menunjukkan persentase semua kesalahan yang dapat diperbaiki.

Mask mAP tanpa pembedaan kelas tetap 83,10% saat hanya label diganti. Kenaikan AP berbasis kelas pada kontrol tersebut terjadi dengan mask yang sama. Saat skor ikut berubah, pemeringkatan dan kandidat yang lolos ambang juga berubah. ROI v2 dari arsip memiliki pelatihan khusus kopi dan masukan geometri. Perbandingannya dengan kepala linear tidak mengisolasi pengaruh satu komponen.

[Laporan acuan](../auliya-1280-2026-12-24/README.md) · [Pemeriksaan pengulangan](verification/replay.csv) · [37 kondisi dan seed](detection/metrics.csv) · [Hasil per kelas](detection/classes.csv.gz) · [Prediksi per objek](detection/predictions.csv.gz)

## Uji lintas kelompok dengan lokasi objek dari anotasi

Terdapat [2.146 foto beranotasi dan 3.858 objek](audit/contract.json). Setiap foto menjadi data uji tepat sekali. Pada setiap fold, dua kelompok lain menyediakan data pelatihan dan validasi. Kelas 0–17 berjumlah 3.306 objek, termasuk biji normal. Ketiga kelas benda asing dilaporkan terpisah dalam ukuran 21 kelas karena arsip mencatat sampel yang dipakai ulang. Seluruh 21 label tetap bersaing, sehingga prediksi positif palsu dari kelas tambahan masuk hitungan F1 kelas utama.

Setiap potongan RGB memakai kotak dan poligon anotasi dari foto asli, konteks 0,14, pelemahan latar 0,35 dan keluaran 224 × 224. ConvNeXt-Tiny ImageNet dibekukan. Kepala linear dilatih 24 epoch pada tiga seed dengan urutan sampel serta inisialisasi yang dipasangkan. NATIVE memakai potongan 224 apa adanya. SCALE mengecilkannya ke 160 lalu menambah tepi abu-abu hingga kembali ke 224. LOW mengecilkan ke 160 lalu memperbesar kembali ke 224. Setiap objek dalam SCALE dan LOW mengalami transformasi tepat 12 kali. Jumlah 54 pelatihan mencakup 27 pada pembagian resmi dan 27 pada pemeriksaan sensitivitas.

### Hasil utama pada potongan NATIVE

Semua nilai F1 adalah rerata tiga seed. Setiap fold mendapat bobot sama. Satuan selisih adalah poin persentase, dihitung sebelum pembulatan.

| Kelompok uji | NATIVE | SCALE | LOW | SCALE dikurangi NATIVE | Seed SCALE positif |
|---|---:|---:|---:|---:|---:|
| A, 1.160 objek utama | 51,52% | 51,09% | 51,84% | −0,43 | 0/3 |
| B, 1.060 objek utama | 61,25% | 61,10% | 60,88% | −0,15 | 1/3 |
| C, 1.086 objek utama | 64,53% | 64,28% | 63,77% | −0,25 | 2/3 |
| **Rerata Macro-F1 18** | **59,10%** | **58,82%** | **58,83%** | **−0,28** | **3/9** |

SCALE mengubah jumlah benar sebesar +2,67 di A, −2,67 di B dan −3,33 di C. LOW mengubahnya sebesar +6,00 di A, −5,00 di B dan −6,33 di C. Kriteria yang ditetapkan meminta peningkatan rerata Macro-F1 dan jumlah benar serta kenaikan F1 pada sedikitnya dua seed di setiap fold. SCALE lulus di nol fold dan LOW hanya di A. Pada tiga cacat lokal, SCALE mengubah Macro-F1 sebesar +1,44 poin di A, −0,67 di B, dan −2,29 di C.

Pada uji dengan input SCALE, model yang dilatih dengan SCALE memperoleh 59,32% dibanding 53,88% untuk NATIVE. Pada uji dengan input LOW, LOW memperoleh 58,82% dibanding 57,79% untuk NATIVE. Manfaat pada gangguan yang sama seperti saat latihan tidak terbawa secara konsisten ke potongan asli. SCALE mengubah ukuran tampak serta tepi potongan. Uji ini tidak mengukur efek mengubah resolusi foto penuh pada YOLO.

[Pembagian](audit/splits.csv) · [Rerata](results/means.csv) · [Rerata antar-fold](results/equal_folds.csv) · [Per seed](results/metrics.csv) · [Per kelas](results/classes.csv.gz) · [Variasi V1–V5](results/variations.csv) · [Prediksi](results/predictions.csv.gz) · [Selisih berpasangan](results/paired.csv)

### Kepekaan terhadap sampel

Empat foto yang terhubung melalui dua blok kemiripan visual B dan C memuat 18 anotasi. Setelah seluruh foto ini dikeluarkan dari setiap peran dan model dilatih ulang, selisih SCALE terhadap NATIVE tetap negatif pada ketiga fold dan menjadi −0,37 poin secara rata-rata. Tabel juga memuat pemeriksaan yang hanya membatasi objek saat evaluasi, dengan model resmi yang sama.

Dalam 5.000 pembobotan ulang berpasangan, rentang deskriptif 95% untuk selisih SCALE terhadap NATIVE adalah −1,79 hingga +0,90 poin di A, −1,54 hingga +1,13 di B, serta −2,02 hingga +1,51 di C. Semuanya melintasi nol. Data mendukung keputusan mempertahankan acuan, tetapi belum menetapkan bahwa SCALE merugikan atau kedua metode setara.

Unit pembobotan terdiri atas 1.351 foto A, 273 blok B dan 54 blok C. Tampilan berulang biji yang sama mungkin masih ada. Identitas fisik tidak terverifikasi dan blok visual untuk A belum tersedia. Validasi internal juga dapat berbagi blok dengan data latih. Kepala linear memakai jumlah epoch tetap tanpa pemilihan berdasarkan validasi. Hasil ini tetap eksploratif karena kelompok telah diperiksa selama pengembangan.

[Rancangan sensitivitas](SENSITIVITY.md) · [Tiga kondisi sampel](results/contrasts.csv) · [Pembobotan](WEIGHTING.md) · [Rentang hasil](verification/weighting.csv)

## Kesalahan yang layak diperiksa

Pada potongan anotasi NATIVE, F1 biji berlubang satu hanya 26,32% di A, 32,00% di B dan 24,81% di C. Pada prediksi aktual YOLO dengan ROI v2 penuh di A, dari 65 label biji berlubang satu, rata-rata 20,67 benar dan 31 diklasifikasikan berlubang lebih dari satu. Dari 63 biji normal, rata-rata 13 benar dan 20 diklasifikasikan sebagai biji muda.

[Daftar inspeksi](verification/directions_inspect.csv) memuat 36 objek yang mendapat label salah yang sama oleh ketiga seed ROI v2 pada tiga arah terpilih setelah melihat hasil. Ada 20 kasus satu lubang menjadi lebih dari satu, 10 normal menjadi muda dan 6 normal menjadi satu lubang. Angka ini adalah jumlah objek dengan kesepakatan ketiga seed. Daftar ini merupakan subset kesalahan, tanpa penetapan bahwa anotasi keliru. [Semua arah kesalahan](verification/directions.csv) juga tersedia.

**Prioritas penelitian** adalah mengonfirmasi apakah perbaikan label tetap besar pada B dan C dengan beberapa detektor, kemudian memeriksa keterlihatan ciri dan definisi label pada contoh yang sering tertukar. Kunci perlakuan baru menggunakan data pengembangan. Hindari memilih konfigurasi dengan memaksimalkan hasil pada 36 objek tersebut. Dataset independen tetap diperlukan untuk klaim generalisasi eksternal. Efek terpisah Haar, MASK2, kontras lokal dan frekuensi-angular belum diukur oleh uji skala ini.

## Status verifikasi

- [54 kepala](fit/) berhasil dilatih ulang dengan parameter dan riwayat yang identik. Perhitungan terpisah dengan scikit-learn cocok untuk 486 baris metrik. Pemeriksaan juga mencakup 37 baris hasil deteksi. [Hasil pemeriksaan](verification/checks.json)
- [129 tes lulus](verification/runtime.json) dengan satu peringatan kompatibilitas pytest dari anyio. [Sidik berkas](SHA256SUMS)
- [Pemeriksaan konfigurasi GPU](verification/preflight.json) lulus untuk tiga fold, masing-masing tiga seed detektor serta tiga seed ROI. **Pelatihan penuh lintas fold belum dijalankan.** Lingkungan hanya menyediakan CPU. Klasifikasi lintas fold berbasis anotasi dan deteksi aktual di Fold A menjawab dua pertanyaan berbeda. Angka yang dilaporkan [penulis dataset](source/README.md) juga disajikan terpisah.
