# Klasifikasi ulang cacat kopi dengan ConvNeXt-Tiny pada Auliya B dan C

Paket ini mereplikasi eksperimen eksploratif 23 Desember 2026. B dan C merupakan data pengembangan yang telah dianalisis sebelumnya. Grup A tidak dipakai. Baca ConvNeXt_Cacat_Kopi_BC.pdf untuk hasil utama dan docs/AULIYA_CONVNEXT_PROTOCOL_2026-12-23.md untuk rancangan sebelum pelatihan kepala baru.

## Temuan dan ruang lingkup

Pada 420 foto C, klasifikasi ulang kandidat YOLO26n-Seg RGB dengan ConvNeXt-Tiny dan ridge menghasilkan 631 dari 1.086 label utama yang tepat. Dengan menambahkan ciri kontras dan ciri global, 69 label diperbaiki dan 27 berubah menjadi salah. Hasil akhirnya 673 tepat dan Macro-F1 65,61%. Pada 129 biji berlubang, model ini benar hingga subkelas pada 36 kasus. Extra Trees dari audit sebelumnya mencapai rerata 38. Periksa juga F1 kedua subkelas karena jumlah benar saja tidak menghitung prediksi berlebih.

Kepala MLP yang diuji sesuai rancangan mencapai rerata Macro-F1 58,94% dengan fitur lengkap. Pemilihan ridge sebagai kandidat lanjutan dilakukan setelah melihat data pengembangan. Tiga seed MLP mengukur variasi kepala klasifikasi. Pengulangan ridge yang deterministik digunakan untuk memasangkan hasil. Hanya satu seed detektor yang digunakan. Tidak ada pelatihan ulang backbone atau perbandingan langsung dengan YOLO26s-Seg Fold A maupun YOLO26l.

## Replikasi pada CPU

Jalankan di Linux dari akar direktori hasil ekstraksi. Lingkungan yang dipakai adalah Python 3.12. Setelah pemasangan dependensi, jalur berikut memakai fitur lokal dan dapat dijalankan tanpa mengunduh bobot jaringan. Direktori tujuan ulang harus belum ada.

```bash
sha256sum -c --quiet SHA256SUMS.txt
sha256sum -c results/protocol.sha256
python -m venv .env
source .env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$PWD/.yolo"
python -m pytest -q tests
python tools/hmr_convnext_check.py inputs results
python tools/hmr_convnext_replay.py inputs results ulang
```

Skrip check menghitung ulang nilai F1 dari prediksi, memeriksa pembagian data dan mencocokkan kepala tersimpan. Skrip replay melatih ulang kepala klasifikasi dari fitur tersimpan, menyusun kembali evaluasi dan mencocokkan 26 tabel dan 41 arsip numerik. Perbandingan numerik menggunakan toleransi. Perubahan versi pustaka atau perangkat dapat memengaruhi hasil. Berkas inference_check.csv berasal dari pembacaan foto asli yang terpisah. Log saat pembuatan paket tersedia di provenance.

## Mencoba satu foto

Jalur ini mengunduh bobot ConvNeXt-Tiny ImageNet-1K V1 dari TorchVision saat pertama dipakai jika belum tersedia di cache. Alamat dan sidik SHA-256 ada di results/encoder.json. Foto contoh berasal dari C dan sudah digunakan dalam pemeriksaan inferensi. Keluaran acuan memuat prediksi model, sehingga tidak dapat diperlakukan sebagai label anotasi.

```bash
python tools/hmr_convnext_predict.py predict results/heads/ridge_B.npz example/sample.jpg example/boxes.json > prediksi.json
diff -u example/expected.json prediksi.json
```

Masukan berupa foto asli dan daftar kotak JSON dalam piksel dengan susunan [[x1,y1,x2,y2], ...] yang dibatasi hingga tepi gambar. Program mengklasifikasikan setiap kotak yang diberikan. Deteksi, penyaringan skor dan pembuatan mask dilakukan terpisah. Pasangan ridge_B.npz dan ridge_B.json memuat bobot kepala, statistik serta nama kelas. Keduanya harus berada di folder yang sama. Model MLP untuk empat varian dan tiga seed juga tersedia di results/heads.

## Membaca berkas hasil

- inputs memuat data acuan, indeks pasangan, ciri lokal, pembagian, dan hasil pembanding studi sebelumnya. Rekap YOLO dan Extra Trees dapat dilihat pada inputs/means.csv, tugas fixed_BC. Angka AP dan F1 dalam tabel umumnya berupa proporsi. Kolom berakhiran pp menyatakan poin persentase.
- results/transfer_summary.csv merangkum tugas fixed dengan skor YOLO asli dan lin55 dengan skor gabungan terdahulu. Kedua tugas memakai kandidat deteksi dari B ke C. Ambang awal klasifikasi ulang adalah 0,05. Kandidat di bawahnya mempertahankan label dasar. F1 dan jumlah benar pada titik operasi memakai skor minimal 0,25 dan IoU kotak minimal 0,50. AP mask memakai pemeringkatan lintas skor dan IoU 0,50 sampai 0,95. Tugas gt_BC dan gt_CB memberi lokasi melalui anotasi. Hasilnya hanya berlaku untuk klasifikasi pada lokasi yang diketahui.
- Keluaran klasifikasi memiliki 21 kelas. Macro-F1 dan AP utama merata-ratakan ID 0 sampai 17. Kelas 0 berarti lubang lebih dari satu, kelas 1 berarti satu lubang. F1 lubang adalah rerata kedua F1 dengan label tetap terpisah. ID 21 pada matriks kebingungan menandai sisi tanpa pasangan. Kesalahan terhadap tiga kelas di luar 18 kelas utama tetap dapat mengurangi F1 kelas utama.
- S memuat 768 fitur ConvNeXt. G memuat 37 ciri global. GI menambah 17 ciri kontras dasar. GID memuat 89 ciri lengkap. U memuat 74 ciri tanpa urutan sudut. S_GID, S_GI dan S_U menggabungkan blok terkait dengan S. S_perm mengacak urutan 16 nilai kontras per kandidat. Pengujian ini mengukur ciri spasial lokal dan belum mengisolasi efek prapemrosesan frekuensi citra penuh.
- results/cv_summary.csv merangkum validasi silang tiga lipatan pada 795 foto dari B dan C. Kelima pembagian memakai ulang 2.506 anotasi, termasuk 2.146 objek utama dan 240 biji berlubang. Pembagian blocked menyatukan foto yang terhubung oleh kemiripan visual. Identitas spesimen fisik belum terverifikasi. Lihat inputs/cv5_membership.csv.gz dan inputs/photo_blocks.csv.
- results/object_predictions.csv.gz, ap.csv, ridge_class_metrics.csv dan ridge_corrections.csv memuat bukti per objek dan per kelas. Lihat results/unmatched_gt.csv untuk audit anotasi yang tidak memperoleh pasangan dan results/thresholds.csv untuk perubahan titik operasi. Ambang pada C diperiksa secara deskriptif. Tentukan ambang penerapan pada validasi sumber.
- results/paired.csv dan ridge_paired.csv mengikuti tiga pengacakan awal. results/order30_summary.csv memuat analisis tambahan dengan 30 pengacakan, termasuk tiga pengacakan awal. Pengeluaran 20 foto yang memuat pola 1109 atau 1112 mengubah komposisi sampel. Pada subset sisanya, F1 lubang ridge dengan urutan asli mencapai 24,28% dan rerata urutan acak 24,13%. Selisih ini belum membuktikan keunggulan arah yang dapat digeneralisasi.
- Rentang pada laporan berasal dari 5.000 pembobotan ulang per blok dengan prediksi tetap. Rentang ini tidak mencakup pelatihan ulang detektor atau ketidakpastian sumber data baru.

## Ekstraksi ulang opsional

Jika seluruh foto dan bobot YOLO diperlukan, ikuti bagian regenerasi paket Replikasi_Lubang_BC.zip sampai langkah stage, crops dan detect. Gunakan bundel pilot dan checkpoint yang disebut dalam protokol, lalu tunjukkan variabel BC ke direktori yang memuat dev, B.csv, C.csv, B.npy, C.npy dan proposals. Arsip ini hanya menyertakan satu foto contoh. Perintah berikut menguji ekstraksi ConvNeXt dan inferensi kepala ridge pada 20 foto, tanpa menimpa hasil acuan.

```bash
python tools/hmr_convnext_extract.py "$BC" inputs baru
mkdir -p uji_foto
cp -r results/heads results/transfer_BC_0.npz uji_foto/
python tools/hmr_convnext_predict.py smoke "$BC" inputs uji_foto
diff -u results/inference_check.csv uji_foto/inference_check.csv
```

Bandingkan input_sha256 dan embedding_sha256 pada baru/encoder.json dengan results/encoder.json. Waktu eksekusi dapat berbeda.

## Asal dan integrasi kode

Protokol serta catatan pilot mengikuti commit 3296fd4b7741790a06b2f078566b6f5270117b87 di repositori ediprin/coffee-bean-detection. Salinan terdapat dalam provenance. Skrip dapat dijalankan langsung dari paket ini. Jika diperlukan untuk integrasi pada checkout terpisah yang sesuai, urutan patch adalah HMR.patch, BC.patch, Local.patch dan ConvNeXt.patch. Jika ketiga tahap awal sudah terpasang, cukup periksa dan terapkan patch terakhir. Perubahan tersimpan lokal. Tidak ada pengiriman ke GitHub.

- [Protokol pilot pada repositori](https://github.com/ediprin/coffee-bean-detection/blob/3296fd4b7741790a06b2f078566b6f5270117b87/docs/AULIYA_ROBUSTA_SNI_FREQUENCY_PROTOCOL_2026-11-26.md)
- [Bobot resmi ConvNeXt-Tiny](https://docs.pytorch.org/vision/0.25/models/generated/torchvision.models.convnext_tiny.html)
- [Regresi ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
