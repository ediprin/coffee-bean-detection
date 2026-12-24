# Kontrol resolusi inferensi YOLO26s-Seg pada Fold A

Protokol dikunci pada [82a3701](https://github.com/ediprin/coffee-bean-detection/commit/82a370184ebea56fa5b01ac007cfe87c3f1ccb0e). Keluaran 1280 memakai bobot T1_HAAR hasil pelatihan yang sama dengan acuan 640, filter ISO, NMS lintas kelas dan 21 kelas aktif. Perubahan resolusi pada inferensi tidak mengukur pelatihan pada 1280.

## Grup A dan perbandingan dengan validasi B+C

**Menaikkan resolusi inferensi saja belum menyamai klasifikasi ulang per objek.** Pada Grup A, 1280 memperbaiki 212 objek dan kehilangan 202 objek yang semula benar. Pada B+C terdapat tiga perbaikan dan 173 kehilangan. Jumlah bersih menyembunyikan perubahan besar pada objek yang berbeda.

Pengukuran Grup A mencakup 1.351 foto, 1.352 anotasi dan 1.160 objek dari 18 kelas utama. Kotak dipasangkan tanpa memandang kelas pada IoU 0,50 dan skor minimal 0,25. Baris fusi memakai 45% skor YOLO dan 55% peluang ConvNeXt-Tiny ROI v2. Pada baris ROI, kandidat berskor minimal 0,05 memakai peluang ROI sepenuhnya. Keduanya memakai potongan dari RGB asli dan satu detektor 640. Metrik dan jumlah objek adalah rerata tiga seed pengklasifikasi.

| Aturan | Benar / 1.160 | Salah kelas | Terlewat | Macro-F1 | Mask mAP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLO 640 | 381 | 744 | 35 | 30,07% | 17,95% |
| YOLO 1280 | 391 | 628 | 141 | 34,28% | 21,54% |
| 640 dan fusi | 660 | 474 | 26 | 55,76% | 42,70% |
| 640 dan ROI | 727 | 419 | 14 | 61,27% | 46,11% |

Selisih Macro-F1 1280 terhadap 640 langsung adalah +4,21 poin dengan rentang deskriptif 95% +0,72 hingga +7,50 melalui 5.000 pembobotan berpasangan menurut foto. Selisih terhadap fusi mencapai −21,48 poin dan terhadap ROI −26,99 poin. Pada 991 objek utama yang sama-sama memiliki pasangan, jumlah benar naik dari 345 ke 385. Ada 206 perubahan salah menjadi benar dan 166 perubahan benar menjadi salah. Enam objek tanpa pasangan menjadi benar dan 36 yang semula benar kehilangan pasangan.

Pada skor minimum kandidat 0,001, kedua resolusi menemukan 1.156 objek utama yang sama. Ketika skor operasi 0,25 diterapkan, 31 dari 1.156 objek kehilangan pasangan pada 640 dan 137 pada 1280. Jumlah prediksi tanpa pasangan untuk seluruh 21 kelas naik dari 10 ke 98. AP mask saat seluruh kelas dilebur berubah dari 83,10% menjadi 83,81%. Kualitas kandidat tanpa kelas, jumlah benar pada skor operasi dan mAP per kelas mengukur bagian sistem yang berbeda.

| Bagian Grup A | Objek | Benar 640 | Benar 1280 | Perubahan | Benar ROI 640 |
|---|---:|---:|---:|---:|---:|
| V1 | 727 | 298 | 229 | −69 | 514 |
| V2 | 433 | 83 | 162 | +79 | 213 |
| Tiga cacat lokal | 194 | 57 | 56 | −1 | 127,67 |
| Dua jenis lubang | 129 | 35 | 33 | −2 | 69 |
| Biji normal | 63 | 0 | 3 | +3 | 13 |

V1 dan V2 membagi seluruh Grup A. Tiga baris selanjutnya adalah irisan kelas dan tidak boleh dijumlahkan. Untuk biji berlubang satu, jumlah benar turun dari 27 ke 12. Untuk biji berlubang lebih dari satu, jumlah benar naik dari 8 ke 21. Selisih Macro-F1 tiga cacat lokal hanya +0,05 poin, dengan rentang −8,84 hingga +8,55.

[Semua metrik](results/group_a/means.csv) · [Perubahan berpasangan](results/group_a/paired.csv) · [Per kelompok](results/group_a/groups.csv) · [Kontras](results/group_a/contrasts.csv) · [Per kelas](results/group_a/classes.csv) · [Per objek](results/group_a/objects.csv)

### Mengapa V1 dan V2 perlu dipisahkan

Dari 696 perubahan label pada 991 objek bersama, 619 atau 88,94% mengarah ke kelas dengan median ukuran latih yang lebih besar. Rentang deskriptifnya 86,60–91,10%. Pola ini juga terlihat pada V1 (331/378) dan V2 (288/318). Perubahan ke kategori lebih besar terjadi baik pada perbaikan maupun kesalahan baru. Di dalam keluarga ukuran yang sama, 76 dari 90 prediksi kulit kopi dan 42 dari 101 prediksi kulit tanduk bergeser ke ukuran lebih besar. Sebanyak 35 dan 27 prediksi masing-masing keluar dari keluarga tersebut. [Arah perubahan](results/scale_a/directions.csv) · [Kategori kulit](results/scale_a/husk_sizes.csv)

[Pemeriksaan setelah melihat hasil](SCALE_CHECK.md) membandingkan panjang sisi terpanjang kotak setiap objek dengan median latih untuk kelas sebenarnya pada skala 640. Gunakan jarak absolut dalam skala logaritmik. Ukuran nominal objek pada 1280 dua kali ukuran pada 640. Jika ukuran 640 kurang dari 1/√2 kali median latih, ukuran pada 1280 lebih dekat.

| Ukuran yang lebih dekat ke median latih | Objek A | Benar 640 | Benar 1280 | Perubahan | Benar ROI 640 |
|---|---:|---:|---:|---:|---:|
| 1280 | 314 | 50 | 121 | +71 | 141,67 |
| 640 | 846 | 331 | 270 | −61 | 585,33 |

Panjang median pada skala 640 adalah 43,68 piksel untuk V1 dan 28,80 untuk V2. Sebanyak 311 dari 314 objek yang lebih dekat pada 1280 berasal dari V2. Dalam 14 dari 18 kelas, perubahan proporsi benar lebih menguntungkan strata yang mendekati ukuran latih pada 1280. Dengan bobot sama per kelas, selisih perubahan antara kedua strata adalah 26,12 poin. Di V2 saja selisih menyusut menjadi 4,23 poin pada 15 kelas bersama. V1 hanya punya tiga objek dalam strata yang mendekati ukuran latih pada 1280, sedangkan B+C hanya empat.

Ukuran tampak berhubungan dengan arah hasil, tetapi hampir berimpit dengan variasi pengambilan foto. Analisis menggunakan anotasi kelas dan kotak asli sehingga tidak bisa langsung diterapkan untuk memilih resolusi saat inferensi. [Ringkasan](results/strata/summary.csv) · [Kelas bersama](results/strata/shared_classes.csv) · [Per kelas](results/strata/per_class.csv) · [Rasio per objek](results/strata/ratios.csv)

### Batas kesimpulan

Grup A sudah diperiksa sebelumnya. Seluruh hasil bersifat eksploratif. Belum ada pelatihan ulang detektor pada 1280, YOLO26l maupun pengulangan seed detektor. Manfaat tambahan kontras lokal diuji terpisah pada [ROI terlatih](../auliya-roi-local-2026-12-24/README.md). Pengaruh distribusi skor, perubahan skala visual, transformasi ISO dan rasterisasi mask tidak terpisah pada pembesaran inferensi ini.

## Validasi B+C

Pemeriksaan awal 119 foto dan 376 anotasi, 302 di kelas utama. Hasil langsung 1280 adalah 100 benar, Macro-F1 36,48% dan mask mAP50–95 30,99% pada 18 kelas utama. Sebanyak 92 foto dari 23 batch penuh dipulihkan setelah jeda dengan mencocokkan berkas sumber, urutan, ukuran masukan, identitas kelas dan kotak anotasi. Seluruh foto lain diproses menggunakan konfigurasi yang sama. Nilai AP mask dari hitung ulang matriks IoU cocok dengan validator. Waktu pemrosesan parsial tidak digunakan sebagai pengukuran biaya.

Seluruh prediksi dan IoU per foto disimpan di [inputs/bc_iso](inputs/bc_iso/). Sidik ada di [inputs/bc_iso.sha256](inputs/bc_iso.sha256).

### Diagnosis pada objek yang sama

| Aturan | Benar / 302 | Salah kelas | Terlewat | Macro-F1 | Mask mAP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLO 640 | 270 | 30 | 2 | 88,70% | 83,62% |
| YOLO 1280 | 100 | 175 | 27 | 36,48% | 30,99% |
| 640 dan fusi | 281 | 19 | 2 | 91,94% | 87,58% |
| 640 dan ROI | 274 | 26 | 2 | 89,63% | 85,76% |

Pada 275 objek dengan pasangan kotak di kedua resolusi, jumlah yang benar turun dari 247 menjadi 100. Dari objek yang sebelumnya benar, 150 berganti menjadi label salah dan 23 kehilangan pasangan. Tiga label salah menjadi benar. Pada 21 kelas, prediksi tanpa pasangan naik dari 3 menjadi 40. AP mask ketika kelas dilebur turun dari 93,49% menjadi 89,58%. Perbedaan definisi membuat angka ini hanya dapat dibandingkan antarkondisi dengan kelas dilebur.

Selisih Macro-F1 langsung adalah −52,22 poin dengan rentang deskriptif 95% −56,80 hingga −46,35 dari 5.000 pembobotan eksponensial berpasangan pada 71 blok. Penurunan jumlah benar terlihat di B maupun C. Perubahan ukuran masukan pada model yang sudah dilatih turut mengubah skala objek terhadap filter dan fitur. Penyebab spesifik penurunan belum diisolasi.

[Semua metrik](results/bc_iso/means.csv) · [Perubahan berpasangan](results/bc_iso/paired.csv) · [Per kelompok](results/bc_iso/groups.csv) · [Kontras](results/bc_iso/contrasts.csv) · [Per kelas](results/bc_iso/classes.csv) · [Per objek](results/bc_iso/objects.csv)

## Menjalankan evaluasi ulang

Gunakan Python 3.12 dan dependensi paket geometry. Dari akar repositori, pulihkan [paket acuan](../auliya-hmr-2026-12-23/README.md) ke direktori baru. Kode perbandingan tidak memerlukan foto atau checkpoint. Nilai 21 pada kolom label menandakan tidak ada pasangan. Baca hasil B+C dan Grup A secara terpisah.

```bash
python docs/evidence/auliya-hmr-2026-12-23/restore.py geometry --extract
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=docs/evidence/auliya-1280-2026-12-24
python tools/hmr_res1280_eval.py outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs "$D/inputs" bc_iso outputs/check_bc_iso
```

## Pemulihan proses Grup A

Setiap arsip di checkpoints menyimpan segmen prediksi 1280 berdasarkan urutan loader, indeks awal inklusif dan indeks akhir eksklusif. Arsip tidak memuat citra. Cakupan berbeda-beda menurut orientasi dan kelas sepanjang proses. Jangan menginterpretasikan potongan ini sebagai sampel acak atau sebagai angka pengujian final.

```bash
D=docs/evidence/auliya-1280-2026-12-24
python tools/hmr_res1280_checkpoint.py "$D/inputs/order_group_a.csv" "$D/checkpoints" restore --out outputs/resume_a
```

Perintah di atas merekonstruksi dan memeriksa semua berkas dari indeks nol secara berurutan. Jika jumlah foto kurang dari 1.351, gunakan jumlah terverifikasi sebagai N. Lanjutkan dengan sumber foto, checkpoint dan manifest asli melalui skrip berikut. Jangan menjalankan perintah lanjutan jika seluruh foto sudah tersedia.

```bash
python tools/hmr_res1280_capture.py "$GROUP_A_DIR" "$T1" outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs/split.csv group_a outputs/continued --resume-from outputs/resume_a --count "$N" --reuse-masks
```

Setiap segmen lengkap dan hasil analisis baru disimpan melalui commit lalu diverifikasi pada cabang riset GitHub. Perubahan urutan berkas, kelas atau kotak membatalkan proses pemulihan.

## Perubahan label dan ukuran tipikal kelas

Pemeriksaan [eksploratif](../../AULIYA_SKALA_OBJEK_2026-12-24.md) ini memakai median panjang sisi terpanjang kotak pada 2.130 anotasi latih B+C. Angka tersebut adalah ukuran dalam piksel pada skala 640. Dari 275 objek yang dipasangkan di kedua resolusi, 167 berubah label. Sebanyak 149 dari 167 perubahan (89,22%) mengarah ke kelas dengan median ukuran lebih besar pada data latih. Rentang pembobotan blok 95% adalah 81,63–94,57%. Arahnya sama di B (58/66) dan C (91/101). Pada 150 prediksi benar yang berubah menjadi salah, 136 beralih ke kelas yang cenderung lebih besar.

Pada 52 objek kulit kopi yang mempunyai pasangan di kedua resolusi, hanya 29 tetap diprediksi sebagai kulit kopi pada keduanya. Sebanyak 21 dari 29 bergeser ke kategori lebih besar dan delapan tetap. Sebanyak 23 keluar dari keluarga kulit kopi. Untuk kulit tanduk, 40 dari 48 tetap dalam keluarga, tujuh bergeser naik dan 33 tetap. Ini bukti deskriptif tentang pergeseran label. Kausalitas, daya tahan lintas seed detektor dan performa setelah pelatihan resolusi tinggi belum ditentukan.

[Tabel arah](results/scale_bc/directions.csv) · [Median latih](results/scale_bc/train_sizes.csv) · [Kategori kulit](results/scale_bc/husk_sizes.csv) · [Transisi per objek](results/scale_bc/object_shifts.csv)

```bash
python tools/hmr_res1280_scale.py outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs/train.csv "$D/results/bc_iso/objects.csv" outputs/check_scale_bc
```

## Pemeriksaan replikasi dan seed

[Audit seed detektor](DETECTOR_SEEDS.md) memeriksa satu checkpoint T1_HAAR. Dua seed detektor tambahan masih memerlukan pelatihan. Gunakan perintah berikut setelah memulihkan paket geometry ke folder kosong seperti di atas. Untuk setiap kelompok, pemeriksa mengulang evaluasi dan diagnosis skala dari keluaran model. Ia membandingkan delapan berkas evaluasi dan lima berkas diagnosis dengan hasil terbitan. Toleransi absolut dan relatif tabel CSV adalah 10⁻⁶. Matriks dan tipe datanya harus identik. Pengulangan ini menguji perhitungan metrik dari prediksi yang disimpan, tanpa melatih model atau memproses foto lagi.

```bash
python tools/hmr_res1280_verify.py outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs "$D" outputs/replay_bc --splits bc_iso
```

[Catatan verifikasi B+C](verification/bc_iso.txt) mencakup 119 foto, 376 anotasi dan 302 objek utama.

[Pemeriksaan dua kelompok](verification/both.txt) berhasil mereproduksi seluruh 26 berkas utama dan memeriksa kembali seluruh 1.351 arsip per foto. Sesudah penghentian sementara pada foto ke-504, proses dilanjutkan dengan mengecek ulang sumber, kelas, urutan dan posisi kotak. Empat belas segmen data [dipulihkan dari GitHub](verification/github.jsonl) dan dibandingkan dengan cache lokal. Semua berkas per foto identik. [Hasil tes](verification/tests.txt) menyertakan versi perangkat lunak. Cek seluruh sidik dan ulangi dari direktori baru.

```bash
(cd "$D" && sha256sum -c SHA256SUMS)
REF=outputs/auliya-hmr/Replikasi_Geometri_ROI
python tools/hmr_res1280_verify.py "$REF/inputs" "$D" outputs/replay_all
python tools/hmr_res1280_strata.py "$REF/inputs" outputs/replay_all outputs/check_strata
```
