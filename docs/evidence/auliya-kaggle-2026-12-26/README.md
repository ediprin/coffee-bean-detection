# Pelatihan Auliya ABC di Kaggle

**Jalankan satu fold dalam satu versi Kaggle.** Mulai dengan A. Pindah ke B dan C setelah status fold sebelumnya COMPLETE. Bila sesi harus dijeda, gunakan lagi fold yang sama dan hasil simpanan terakhir yang utuh.

[Notebook GitHub](../../../notebooks/Auliya_ABC_Kaggle.ipynb) · [Unduh notebook ringan](https://raw.githubusercontent.com/ediprin/coffee-bean-detection/ac90ce0dbcfde5d2476a5898f7e18dae163e9649/notebooks/Auliya_ABC_Kaggle.ipynb) · [Protokol ABC](../auliya-abc-2026-12-24/PROTOCOL.md) · [Sumber dataset](../auliya-abc-2026-12-24/source/README.md)

## Cara menjalankan

1. Impor notebook portabel dari chat atau notebook ringan dari GitHub di [Kaggle](https://www.kaggle.com/code). Keduanya menjalankan kode yang sama. Versi portabel menyertakan seluruh kode dalam sel terkompresi. Versi ringan mengambil satu arsip dengan revisi tetap dan memeriksa SHA-256 sebelum dipakai.
2. Unggah **Auliya_v4_A.zip** dan **Auliya_v4_BC.zip** sebagai dataset privat. Pasang keduanya melalui **Add Input** pada semua fold. Bila memakai data sendiri, sediakan JPEG dan label asli versi 2 dalam susunan train, valid, test. Pemeriksaan membandingkan isi 4.292 berkas dengan inventaris. Nama direktori terluar boleh berbeda. [Sidik ZIP](INPUT_SHA256SUMS)
3. Pilih satu GPU, aktifkan Internet dan biarkan notebook privat. FOLD bernilai A, MODE bernilai TRAIN, RESUME bernilai False. Jalankan **Save Version → Save & Run All**. Bila ingin memeriksa data dengan CPU dulu, ubah MODE ke CHECK. Mode ini tidak melatih model atau mengunduh bobot.
4. Buka **Output** dari versi yang berhasil disimpan. Unduh semua arsip dari satu versi dan periksa status pada sel terakhir. Kirim LAPORAN ke chat untuk meninjau hasil. Untuk menyimpan model juga, lampirkan pula paket MODEL dan LANJUT yang sesuai. Jangan gabungkan beberapa versi dengan nama berkas sama.

A dan BC pada nama ZIP hanya menunjuk bagian data untuk pengiriman. Pengaturan FOLD memilih daftar resmi [train, val dan test](../auliya-abc-2026-12-24/audit/splits.csv). Setiap fold mempunyai tiga seed YOLO26s-Seg T1_HAAR dan tiga seed ConvNeXt-Tiny ROI v2. YOLO memakai ukuran 640, mask ratio 2, maksimal 80 epoch dan patience 25. ISO digunakan saat inferensi. ROI memakai 25 epoch dan ukuran 224. Evaluasi menyilangkan ketiga detektor dengan ketiga pengklasifikasi. Ketiga fold memberi 18 pelatihan dan 27 pasangan. Sembilan pasangan dalam satu fold berbagi model yang sama sehingga hasil harus diringkas per seed detektor.

## Berkas keluaran per fold

| Paket contoh untuk A | Isi | Kegunaan |
|---|---|---|
| AULIYA_A_LAPORAN.zip | Konfigurasi, status, SHA-256, riwayat pelatihan, CSV dan prediksi jika tersedia | Analisis di chat dan pemeriksaan kelengkapan |
| AULIYA_A_MODEL_s0.zip sampai s2 | best.pt dan best_roi_v2.pt per seed | Inferensi dan penataan bobot terbaik |
| AULIYA_A_LANJUT_s0.zip sampai s2 | last.pt dan last_roi_v2.pt per seed | Melanjutkan pelatihan yang belum selesai dan arsip |

Pada fold lengkap tersedia tujuh ZIP. Saat sesi dijeda, jumlahnya mengikuti pekerjaan yang sudah dimulai. Proposal gambar, data latih dan kunci akses tidak disertakan dalam daftar berkas ekspor. Perekaman hasil berlangsung di /kaggle/working. Gunakan [dokumentasi notebook Kaggle](https://www.kaggle.com/docs/notebooks) untuk pengelolaan versi dan output.

### Saat waktu terbatas

HOURS bernilai delapan secara bawaan. Sisakan waktu sebelum batas aktual sesi karena data, validasi dan penyimpanan juga membutuhkan waktu. Jeda terencana diperiksa antar-epoch atau antarpekerjaan. Penyalinan ke ZIP dilakukan pada epoch pertama, setiap lima epoch, saat jeda dan setelah tiap pekerjaan. Dengan PAUSE_AFTER bernilai 1, satu epoch dapat dipakai untuk menguji alur simpan terlebih dahulu. Kembalikan ke 0 untuk pelatihan penuh.

- **PAUSED** berarti ada jeda terencana. Pasang kedua input foto dan tambahkan output versi pribadi sebelumnya melalui Add Input. Tetapkan FOLD yang sama dan RESUME = True. PREVIOUS_OUTPUT boleh kosong bila hanya ada satu hasil yang sesuai. Jika ada beberapa versi, isi dengan jalur folder berisi keseluruhan ZIP dari satu versi. Jika output masih ada di working pada sesi yang sama, gunakan RESUME = False.
- **RUNNING** menandai salinan sementara. Gunakan hanya jika semua arsip sesuai manifest dan berasal dari sesi milik sendiri. Pemulihan memeriksa sidik berkas sebelum memuat bobot. Jangan memuat checkpoint dari pihak yang tidak dipercaya.
- **COMPLETE** berarti enam pelatihan dan tiga evaluasi selesai. Bobot last YOLO yang sudah difinalisasi dapat kehilangan kondisi optimizer. Pelatihan selesai dilewati ketika melanjutkan. Evaluasi yang terputus perlu diulang.
- Jika Kaggle memutus sesi sebelum sempat menerbitkan Output, hanya versi yang masih dapat diakses yang bisa dipulihkan. Pemulihan YOLO memakai mekanisme [resume Ultralytics](https://docs.ultralytics.com/modes/train/). Pelatihan GPU yang dilanjutkan tidak dijamin identik secara numerik dengan pelatihan tanpa jeda.

Jika akses ke server bobot terhalang, tambahkan yolo26s-seg.pt dan convnext_tiny-983f1562.pth dari sumber resmi sebagai Input. Sidik keduanya harus sesuai dengan CHECK_A.json. Pemasangan dependensi memakai [Ultralytics 8.4.210](https://pypi.org/project/ultralytics/8.4.210/). Ketersediaan Internet atau paket lokal yang cocok tetap diperlukan.

## Menyusun kembali hasil di Drive

Target yang direncanakan mengikuti susunan eksperimen Colab yang ada di Coffee_Bean_Detection/experiments dengan folder baru auliya-abc-kaggle-v1. Di bawahnya ada fold_A, fold_B, fold_C dan masing-masing seed_0 sampai seed_2. T1_HAAR menyimpan weights/best.pt, weights/last.pt, results.csv dan parameter. TWO_STAGE_ROI_V2_MASK_FOCAL menyimpan kedua bobot dan riwayat ROI. evaluation_grid2 menyimpan hasil tiap seed detektor. Pada tingkat fold tersedia summary.csv dan per_detector.csv setelah evaluasi pertama selesai. Periksa status sebelum menyimpulkan hasil akhir.

Tahap pengunduhan Kaggle dan impor ke Drive terpisah. Skrip berikut memeriksa paket dan menghasilkan struktur lokal yang siap diimpor tanpa menjalankan checkpoint. Gunakan satu direktori masukan berisi berkas ZIP asli dari satu versi dan lokasi keluaran baru. Jika hanya ada LAPORAN, hilangkan opsi --require-all. Daftar berkas yang belum ada dicatat di receipt.json.

```bash
python tools/hmr_kaggle_transfer.py incoming/A A verified/A --require-all
```

Saat mengunggah ke Drive, gunakan hanya berkas yang tervalidasi. Jika hasil sebelumnya sudah ada, cocokkan sidik dan gunakan subfolder versi baru bila isinya berbeda. Asal eksekusi tetap Kaggle. Tidak ada penulisan otomatis ke akun Drive atau GitHub oleh notebook.

## Replikasi dan pemeriksaan

```bash
export PYTHONPATH="$PWD/src:$PWD/tools"
python tools/hmr_kaggle_pack.py --out /tmp/runner.zip
python tools/hmr_kaggle_notebook.py --portable --output /tmp/Auliya_ABC_Kaggle_Portabel.ipynb
python -m pytest -q tests/test_hmr_kaggle*.py
```

Untuk membentuk ulang kedua paket data dari sumber asli lengkap, gunakan `python tools/hmr_kaggle_data.py bundle "$SRC" "$SRC" "$OUT"`. Pengujian integrasi CPU opsional menggunakan KAGGLE_TEST_DEVELOPMENT yang menunjuk direktori development Fold A, tanpa membuka foto uji. Lihat [catatan pengujian](validation.json), [A](CHECK_A.json), [B](CHECK_B.json), [C](CHECK_C.json) serta [daftar sumber](source_files.json). Pemeriksaan CPU belum mengukur performa model pada GPU Kaggle.
