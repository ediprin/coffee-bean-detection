# Replikasi uji klasifikasi per objek pada Auliya B dan C

Paket ini memuat laporan, sumber Python, input fitur, seluruh prediksi pada titik operasi, skor, bukti kemiripan, pengujian dan perubahan kode berbentuk patch. Semua perhitungan berasal dari data pengembangan. Grup A tidak dibuka di sini. Tidak ada angka pengujian eksternal baru dalam paket ini.

## Hasil yang diperiksa

1. Hasil utama terdapat di results/means.csv. Pilih task det_BC untuk kandidat dan skor LIN55 bersama. Baris base memakai label LIN55, all_GI dan all_GID memakai prediksi langsung klasifikator 21 kelas pada kandidat yang lolos skor YOLO awal 0,05. Baris special_GID hanya mengoreksi prediksi 0, 1 atau 11 bila probabilitas maksimum mencapai 0,50. Label awal di luar tiga kelas tetap. Keputusan tidak menggunakan label acuan saat inferensi.
2. Untuk skor asli YOLO setelah NMS lintas kelas gunakan fixed_BC. Baris yolo memakai satu label per kandidat. Pada percobaan gt_BC dan gt_CB lokasi berasal dari anotasi. Keduanya tidak mengukur kualitas deteksi. Di jalur ini base adalah CNN diagnostik tanpa skor YOLO.
3. Kode G memakai 37 ciri global. GI menambahkan 17 ciri rata-rata dan banyaknya puncak kontras. GID memuat keseluruhan 89 ciri. GID640 memakai cara yang sama setelah pengecilan foto penuh lalu pembesaran kembali. Modelnya dilatih pada sumber 640. Ukuran crop untuk ciri 224 piksel. Operasi ini berbeda dari filter frekuensi citra penuh dan tidak menyimpulkan apa pun tentang efek Haar, MASK2 atau AF2.
4. Kelas 0 adalah biji berlubang lebih dari satu, 1 satu lubang, 2 bertutul dan 11 pecah. Untuk matriks kebingungan, 21 berarti tidak ada pasangan pada sisi prediksi atau anotasi. Indeks kelas yang sah adalah 0 sampai 20. Skor F1 kelas utama dihitung untuk 0 sampai 17. Semua objek dan prediksi lain memengaruhi FP dan FN. Macro-F1 dan AP dalam CSV berupa proporsi. Kolom delta_pp dan interval adalah poin persentase. Pecahan pada jumlah benar merupakan rerata lintas seed, tanpa ensemble.
5. Pada CSV prediksi per baris, id mengacu ke patterns.csv, roi ke base_proposals.csv untuk deteksi dan indeks dalam grup untuk GT. Nilai −1 berarti tidak tersedia. Kolom gt adalah urutan dalam anotasi foto berbasis nol. assignment.csv menyelaraskan urutan validator ke anotasi memakai kelas dan profil IoU. Nama jalur gambar tidak masuk ke klasifikator.
6. Pada det_BC, selisih jumlah benar GID terhadap GI untuk dua kelas berlubang adalah 98/3. Pola 1109 dan 1112 menyumbang 83/3, yakni 84,69% dari kenaikan bersih. Dua puluh foto yang memuat pola ini juga mencakup lima contoh berlubang lain. Lihat by_pattern.csv, subsets.csv, control_intervals.csv dan leave_one_block.csv. Subset ini dipilih setelah memeriksa data.
7. Hasil validasi campuran memakai crop GT seluruh 795 foto, dengan setiap objek diuji satu kali per pembagian dan seed model. Satu pembagian berisi tiga lipatan. Desain photo menjaga satu foto dalam satu lipatan. Desain blocked juga menempatkan seluruh foto yang terhubung oleh cluster90 dalam satu lipatan, termasuk hubungan lintas grup. Jumlah kelas dan foto per grup diseimbangkan secara serakah. Skor dihitung dari gabungan semua prediksi di luar pelatihan sebelum merata-ratakan seed. Perbedaan antardesain juga dipengaruhi komposisi latih. Desain ini tidak mengukur deteksi YOLO, tidak mengidentifikasi biji secara fisik, dan tidak menggantikan uji eksternal.
8. cv_means.csv dan cv_folds.csv merinci pembagian pertama, seed 261223, termasuk GID640. cv5_summary.csv berisi pembagian pertama serta empat pembagian tambahan untuk G, GI dan GID. Setiap baris merangkum tiga seed klasifikator. Perubahan seed mengacak penanganan nilai seri dalam pembentukan lipatan. Lima pengulangan ini memakai objek yang sama.

## Langkah cepat

Gunakan Python 3.12 seperti pada eksekusi ini. Lingkungan dapat dibuat pada CPU. Jalankan dari direktori hasil ekstraksi. Perintah pertama memeriksa seluruh sidik berkas sebelum membuat berkas lokal tambahan. Hasil ulang ditulis ke direktori baru yang belum ada.

```bash
sha256sum -c --quiet SHA256SUMS.txt
python -m venv .env
source .env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$PWD/.yolo"
python -m pytest -q tests
python tools/hmr_local_verify.py results
python tools/hmr_local_replay.py results ulang
```

Verifikasi singkat menggunakan implementasi F1 scikit-learn untuk membandingkan ulang prediksi dengan skor. Replikasi lengkap dari fitur melatih ulang Extra Trees, menghitung AP dari IoU tersimpan, menjalankan uji sensitivitas dan memeriksa 40 tabel. Selisih numerik lintas pustaka masih mungkin. Versi lingkungan dicatat dalam requirements.txt. Tidak diperlukan bobot YOLO atau gambar untuk langkah ini. Prediksi CNN dan geometri detektor diperlakukan sebagai masukan tetap.

## Keterangan tabel lanjutan

- seeds.csv, means.csv, ap.csv dan ap_fixed.csv menyajikan angka per seed, rerata dan AP per kelas. Skor disimpan menurut jalur yang dinyatakan. Saat label berubah, skornya masih skor acuan. Analisis ini tidak menguji kalibrasi ulang.
- intervals.csv memakai bootstrap 5.000 kali pada foto dengan seed 261223. Kelas bersangkutan selalu diperiksa untuk penyebut tak nol. Interval adalah persentil dari rerata selisih pada seed selaras. Belum ada koreksi pengujian berganda atau variasi antar-detektor.
- blocks.csv berisi uji sensitivitas berbobot eksponensial 5.000 kali per blok dan penghapusan satu blok bergantian. Ini pemeriksaan sensitivitas. Blok pada photo_blocks.csv dibangun per grup, sedangkan blok pada cv_membership.csv dibangun bersama lintas B dan C.
- neighbors.csv.gz menyimpan korelasi tekstur dan MAE untuk 30.700 pasangan kandidat terpilih. Ambang utama 0,90 dan MAE paling besar 10. Ambang 0,80 dan 0,95 menjadi pembanding. Ada tiga pasangan lintas grup yang melewati ambang utama. Definisi ini dapat melewatkan rotasi besar, serta menggabungkan objek berbeda melalui hubungan transitif.
- overlap.csv.gz memuat 3.067 pasangan poligon dalam foto. Peninjauan prioritas adalah id 1279 dan 1280. Kedua label asli masih dipakai. Seluruh citra dipertahankan kecuali dalam analisis sensitivitas yang disebutkan.
- oracle.csv menggunakan subset GT yang diketahui untuk tugas dua kelas dan tiga kelas. Hasilnya bersifat diagnostik. Keluaran two, three dan merged di tabel GT hanya berlaku pada subset yang dimaksud.
- order_means.csv membedakan kontras rata-rata, statistik tanpa urutan, pengacakan dan urutan asli. Pengacakan dilakukan per vektor 16 nilai, tanpa mengubah pusat kandidat, nilai atau radius. Terdapat lima pengacakan dan tiga seed untuk setiap pengacakan. order_intervals.csv memakai statistik tanpa urutan sebagai pembanding.
- control_means.csv menguji bobot setara per pola di sumber, pembatasan jumlah fitur per pemisahan pohon dan penambahan 35 angka acak. Hanya kandidat sesama sumber yang digunakan untuk bobot pelatihan. Pada B ke C, pembobotan setara mengubah Macro-F1 GID sebesar −0,13 poin. Tidak ada dasar kuat untuk mengadopsi pembobotan ini.
- Ciri titik gelap tidak memerlukan anotasi lubang. Latar putih disaring menggunakan intensitas abu-abu di bawah 228 dan pengecualian padding RGB 114. Komponen kontur terbesar ditutup dan diisi. Pada setiap radius, pusat yang cukup jauh dari tepi dievaluasi terhadap 16 sampel. Hingga 12 puncak per radius diurutkan menurut kontras rata-rata. Lima pusat yang berjarak sekurangnya radius terbesar pasangan dipertahankan. Koordinat pada berkas peaks memuat x, y, radius, rerata, nilai keempat terkecil, simpangan baku, harmonik pertama, harmonik kedua dan nilai keempat terkecil dikurangi harmonik kedua. Ini kandidat kontras relatif terhadap ukuran crop. Tidak ada penghitungan lubang berbasis anotasi titik.

## Regenerasi opsional dari citra dan bobot

Protokol pilot dan hasil YOLO historis disalin ke provenance dari commit sumber 3296fd4b7741790a06b2f078566b6f5270117b87 di repositori ediprin/coffee-bean-detection. Data di sini mengikuti bundel pilot pada protokol tersebut. Tautan sumber tertera di dalam protokol. Jangan mengganti arsip ini dengan rilis lain hanya berdasarkan kesamaan judul atau nama penulis.

Paket tidak memuat seluruh foto asli atau bobot YOLO. Jalur berikut memerlukan berkas pilot dan last.pt RGB milik eksperimen B ke C. Perintah berikut mengasumsikan kedua berkas tersebut telah tersedia dalam direktori kerja. Model CNN acuan, prediksi pembanding, kontrak dan pemeriksaan SHA terdapat di provenance. Proses ini tetap memakai prediksi GT CNN arsip. Pelatihan ulang CNN asli dijelaskan di HMR_Audit_BC.zip dari studi sebelumnya.

```bash
set -e
export HMR="$PWD/from_raw"
export BC="$HMR/bc" WORK="$HMR/fine"
mkdir -p "$BC/results" "$BC/trained" "$WORK"
cp auliya-robusta-sni-frequency-colab-v1.zip "$HMR/pilot.zip"
cp last.pt provenance/validation_result.json "$BC/"
cp provenance/trained/*.pt "$BC/trained/"
cp provenance/reference/* "$BC/results/"
cp results/gt_BC.csv results/gt_CB.csv "$WORK/"
python tools/hmr_bc_prepare.py "$HMR" stage
python tools/hmr_bc_prepare.py "$HMR" crops
cmp "$BC/B.csv" provenance/B.csv
cmp "$BC/C.csv" provenance/C.csv
python tools/hmr_bc_prepare.py "$HMR" detect
python tools/hmr_local_groups.py "$BC" "$WORK"
python tools/hmr_local_overlap.py "$BC" "$WORK"
python tools/hmr_local_features.py "$BC" "$WORK" gt
python tools/hmr_local_features.py "$BC" "$WORK" det
python tools/hmr_local_features.py "$BC" "$WORK" low
python tools/hmr_local_trace.py "$BC" "$WORK"
python tools/hmr_local_detector.py bind "$BC" "$WORK"
python tools/hmr_local_study.py "$WORK" gt_BC gt_CB det_BC
python tools/hmr_local_detector.py ap "$WORK"
python tools/hmr_local_native.py "$WORK" "$BC"
python tools/hmr_local_stats.py "$WORK"
python tools/hmr_local_blocks.py "$WORK"
python tools/hmr_local_control.py "$WORK"
python tools/hmr_local_order.py "$WORK"
python tools/hmr_local_cv.py "$WORK"
python tools/hmr_local_cv_repeat.py "$WORK"
python tools/hmr_local_verify.py "$WORK"
```

Untuk memasang perubahan di checkout terpisah pada commit sumber, terapkan patch/HMR.patch, patch/BC.patch, lalu patch/Local.patch berurutan. Dua patch pertama berasal dari studi terdahulu. Jika keduanya sudah diterapkan, cukup gunakan patch terakhir. Verifikasi kondisi checkout terlebih dahulu. Patch terakhir dibuat di salinan lokal berdasarkan arsip penelitian yang berhasil diperiksa, tanpa pengiriman ke GitHub.
