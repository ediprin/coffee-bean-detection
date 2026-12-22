# Seberapa jauh klasifikasi ulang memperbaiki deteksi cacat kopi?

**Audit Auliya • 19 Desember 2026 • Studi pengembangan B dan C serta validasi Fold A**

## Keputusan

Prioritaskan klasifikasi ulang per objek. Bandingkan dua aturan keluaran dengan posisi objek yang sama. Aturan pertama mempertahankan kepercayaan detektor dan hanya memperbarui kelas. Aturan kedua memperbarui skor dan kelas. Pertahankan ukuran sumber crop, geometri dan peredaman latar sebagai variabel eksperimen. Data ini belum mendukung klaim bahwa resolusi asli merupakan penyebab utama peningkatan, atau bahwa masalah biji berlubang sudah teratasi.

## 1. Uji sistem lengkap dari B ke C

Detektor historis YOLO26n-Seg RGB dilatih pada 375 foto Grup B, seed 42, selama 50 epoch. Semua bobot classifier diagnostik yang diterapkan di C dilatih hanya di B, dari awal. Pengujian dilakukan pada 420 foto C, 1.265 anotasi, 1.086 objek utama dan 189 objek dari tiga kelas cacat lokal. Hasil pecahan adalah rerata tiga seed classifier, tanpa ensemble.

| Keluaran pada kandidat yang sama | Macro-F1 18 | Mask mAP18 | Benar / 1.086 | Prediksi tanpa pasangan |
|---|---:|---:|---:|---:|
| YOLO, satu label per kandidat setelah NMS lintas kelas | 30,54% | 17,66% | 322 | 10 |
| Label diperbarui dari crop asli dengan latar diredam, skor YOLO tetap | 52,88% | 37,31% | 561,33 | 10 |
| Label diperbarui dari crop asli tanpa peredaman, skor YOLO tetap | 53,75% | 39,52% | 573,33 | 10 |
| LIN55 memperbarui kelas dan skor, sumber 640 dengan peredaman | 54,22% | 42,12% | 610 | 65,67 |
| LIN55 memperbarui kelas dan skor, sumber asli dengan peredaman | 54,60% | 42,90% | 614,33 | 63 |
| LIN55 memperbarui kelas dan skor, sumber 640 tanpa peredaman | 56,13% | 43,95% | 628,33 | 59,67 |
| LIN55 memperbarui kelas dan skor, sumber asli tanpa peredaman | 56,79% | 44,54% | 637,67 | 65,33 |

Pada ambang skor 0,25 dan IoU kotak ≥0,50, YOLO memasangkan 933 dari 1.086 objek utama. Sebanyak 322 benar, 611 salah kelas dan 153 luput. AP kotak tanpa kelas 95,33% dan AP mask tanpa kelas 84,73% dihitung dengan menggabungkan semua 21 kelas melalui evaluasi terpisah. AP ini tidak menyatakan recall pada ambang 0,25.

Ketika skor YOLO tetap dan classifier memakai RGB asli tanpa peredaman, tiga seed menghasilkan 563, 570 dan 587 prediksi benar. **Kenaikan Macro-F1 sebesar 23,21 poin** memiliki interval bootstrap 95% [20,52, 25,94]. Semua 933 pasangan utama tetap. Kenaikan ini mengukur perubahan label pada objek yang sama.

Memperbarui skor juga menghasilkan tambahan 3,04 poin Macro-F1 [1,82, 4,24] dibanding memperbarui kelas saja. Jumlah prediksi tanpa pasangan bertambah rata-rata 55,33. Sebanyak 65,33 prediksi tanpa pasangan itu dihitung pada seluruh kelas. Analisis duplikasi dan penghitungan cacat masih diperlukan sebelum memanfaatkan sistem untuk penilaian mutu.

### Memisahkan resolusi, latar dan geometri

| Kontras pada sistem B→C | Δ Macro-F1 dalam poin persentase | Interval 95% |
|---|---:|---:|
| Sumber asli dibanding 640, latar diredam | +0,38 | −0,80 hingga +1,64 |
| Sumber asli dibanding 640, latar tidak diredam | +0,65 | −0,34 hingga +1,62 |
| Latar diredam dibanding tidak diredam, sumber asli | −2,19 | −3,56 hingga −0,84 |
| Geometri relatif dibanding vektor nol, sumber asli dengan peredaman | +7,22 | +5,64 hingga +8,96 |

Kedua pembanding resolusi memakai sumber yang sesuai saat pelatihan dan prediksi. Keduanya masih menggunakan input akhir 96 × 96. Hasil sebelumnya sebesar +10,57 poin diperoleh ketika mengganti sumber crop hanya pada inferensi ConvNeXt-Tiny di Fold A. Protokol, grup dan backbone berbeda. Data baru memperjelas mengapa selisih lama belum bisa disebut efek kausal resolusi. Hasil ini juga belum membuktikan kedua resolusi setara.

### Kelas yang tertinggal

| Kelas | GT | YOLO benar | LIN55 benar, RGB asli tanpa peredaman |
|---|---:|---:|---:|
| Biji berlubang lebih dari satu | 61 | 8 | 2,67 |
| Biji berlubang satu | 68 | 0 | 4,67 |
| Biji bertutul | 60 | 19 | 45,33 |

Kenaikan dari 27 menjadi 52,67 objek benar pada tiga kelas lokal berasal terutama dari biji bertutul. Untuk kedua kelas berlubang, **jumlah benar justru turun dari 8 menjadi 7,33 dari 129**. Rata-rata 51,33 objek berlubang diprediksi sebagai biji pecah, dan 23,67 tidak mendapat pasangan. Saat classifier RGB tanpa peredaman mendapat kotak anotasi secara langsung, ia hanya benar pada 13 dari 129 objek berlubang dan memprediksi 51 sebagai pecah. Karena itu, audit visual lubang dan pecahan layak mendapat prioritas bahkan jika lokalisasi diperbaiki.

## 2. Uji classifier dua arah memakai ROI anotasi

Tes ini mengisolasi classifier dari kualitas proposal detektor. Pada C→B, model dilatih dari awal pada seluruh C dan dievaluasi pada B. Tidak ada detektor C→B dalam hasil berikut.

| Sumber dan geometri | B→C, Macro-F1 18 | C→B, Macro-F1 18 |
|---|---:|---:|
| Foto asli tanpa peredaman, relatif | 58,42% | 48,56% |
| Sumber 640 tanpa peredaman, relatif | 57,01% | 48,20% |
| Foto asli dengan peredaman, relatif | 56,92% | 46,94% |
| Sumber 640 dengan peredaman, relatif | 55,98% | 47,82% |
| Foto asli dengan peredaman, tanpa geometri | 48,11% | 40,79% |
| Foto asli dengan peredaman, bentuk intrinsik | 48,58% | 44,77% |

C→B memuat 1.060 objek utama pada 375 foto. Pengaruh sumber asli bertanda berbeda menurut arah transfer ketika latar diredam. Geometri relatif bermanfaat secara agregat, sementara pada B→C tiga kelas lokal di sistem lengkap memperoleh 55,33 benar tanpa geometri dan 46,67 dengan geometri relatif pada versi latar diredam. Ini alasan untuk memeriksa manfaat ukuran secara terpisah per kelompok kelas.

## 3. Audit ulang protokol detektor

Bobot RGB historis memiliki SHA-256 85b9b459fcd5079de3c27f8b897a4bd0c7160efa96bea25957c5eadd4d617ed3. Hasil Mask mAP18 referensi adalah 21,2743%. Pada CPU, Ultralytics 8.4.96 mereproduksi 21,2743%. Dalam 8.4.210, pengaktifan head end-to-end dengan nms=False dan agnostic_nms=False juga memberikan 21,2743%. Jalur NMS eksternal dengan agnostic_nms=False menghasilkan 27,7684%, sedangkan dengan agnostic_nms=True menghasilkan 17,6578%. Pada skor ≥0,25 kedua jalur NMS eksternal menyisakan 828 dan 10 prediksi tanpa pasangan, berturut-turut.

Perubahan jalur inferensi dan pemilihan kandidat mengubah tolok ukur. Kontras utama memakai 17,6578% karena kandidat itu yang diteruskan ke CNN. Dalam studi konfirmatori, laporkan juga pembanding native end-to-end dan tentukan kebijakan kandidat melalui validasi sumber.

## 4. Pemeriksaan ulang Fold A dengan YOLO26s-Seg dan ConvNeXt-Tiny

Tahap pertama memakai T1_HAAR + ISO. Tiga classifier ROI V2 yang sama dengan studi awal digunakan kembali tanpa pelatihan. Mereka dilatih pada crop dengan peredaman. Kondisi RGB tanpa peredaman di sini hanya mengubah input inferensi. Ini berbeda dari CNN B→C yang dilatih secara terpisah untuk setiap sumber.

| Keluaran | Macro-F1 18 | Mask mAP18 | Benar / 302 | Prediksi tanpa pasangan |
|---|---:|---:|---:|---:|
| YOLO TOP1 | 88,70% | 83,62% | 270 | 3 |
| Latar diredam, skor YOLO tetap | 92,31% | 87,13% | 281 | 3 |
| Latar diredam, LIN55 mengganti skor | 91,94% | 87,58% | 281 | 7,67 |
| RGB tanpa peredaman, skor YOLO tetap | 92,96% | 87,73% | 283 | 3 |
| RGB tanpa peredaman, LIN55 mengganti skor | 92,55% | 88,04% | 283 | 8 |

Pada RGB tanpa peredaman dan skor YOLO tetap, kenaikan terhadap TOP1 adalah +4,26 poin Macro-F1 [1,96, 7,99]. Mengganti skor dan kelas sekaligus meningkatkan Mask mAP18 sebesar 0,31 poin relatif terhadap label saja, tetapi menaikkan jumlah prediksi tanpa pasangan. Akurasi objek dan AP tidak selalu mengurutkan metode dengan cara yang sama.

### Risiko kemiripan antara data latih dan validasi

Pemeriksaan berkas identik tidak mendeteksi kemiripan objek di foto berbeda. Seluruh 2.506 crop RGB dalam inventaris B/C memiliki hash piksel yang berbeda. Audit kemiripan berikut merupakan eksplorasi pascahoc.

- Untuk tiap 302 objek utama validasi Fold A, pencarian menggunakan seluruh 2.130 ROI latih tanpa menyaring label kandidat. Enam tetangga dengan deskriptor terdekat dari masing-masing grup diperiksa lebih lanjut.
- Deskriptor awal menggabungkan intensitas dan detail grayscale pusat crop. Korelasi ternormalisasi dihitung pada tekstur pusat 112 × 112 dalam crop 224, menggunakan selisih Gaussian dengan sigma 0,8 dan 3,0. Pencarian mengizinkan translasi hingga 12 piksel dan skala 0,97, 1,00 dan 1,03.
- Kriteria eksploratif menandai korelasi ≥0,90 dan galat absolut rata-rata RGB ≤10 pada skala 0–255. Ada **105 dari 302 objek (34,77%)** dengan pasangan sangat mirip di 66 foto validasi. Sebanyak 15 pasangan berasal dari B dengan B dan 90 dari C dengan C. Semuanya berlabel sama. Tidak ada pasangan lintas grup yang lolos dalam pencarian terbatas ini.
- Ambang korelasi 0,80, 0,85 dan 0,95 menghasilkan 118, 116 dan 73 kecocokan. Pemetaan urutan anotasi diverifikasi dengan membandingkan vektor IoU kotak terhadap seluruh prediksi pada gambar yang sama. Galat absolut maksimum di bawah 0,000005.

| Strata objek utama | N | YOLO benar | ConvNeXt dengan peredaman | ConvNeXt RGB tanpa peredaman |
|---|---:|---:|---:|---:|
| Pasangan sangat mirip terdeteksi | 105 | 105 | 105 | 105 |
| Tidak terdeteksi pada ambang audit | 197 | 165 | 176 | 178 |

Pada 197 objek tanpa pasangan terdeteksi, proporsi benar meningkat dari 83,76% menjadi 89,34% dengan peredaman dan 90,36% tanpa peredaman. Ini proporsi terhadap objek acuan, sehingga tidak memperhitungkan prediksi tanpa pasangan. Sebagai pemeriksaan kedua, jika seluruh foto bertanda dikeluarkan, tersisa 53 foto berisi 100 objek utama dari 18 kelas. Pada subset ini Macro-F1 mencapai 84,48% untuk TOP1, 89,49% untuk peredaman dan skor tetap, dan 91,44% untuk RGB tanpa peredaman dan skor tetap. Beberapa kelas hanya diwakili satu objek. Ini uji sensitivitas pada data pengembangan yang sama.

**Batas interpretasi.** Kecocokan visual belum mengonfirmasi identitas fisik biji atau kebocoran label. Pencarian terbatas dapat melewatkan rotasi, perubahan sudut dan kandidat di luar enam teratas. Komposisi kelas dan grup berbeda antarstrata. Gunakan hasilnya untuk menguji sensitivitas, bukan sebagai perkiraan besarnya bias.

## 5. Protokol, batas dan keputusan penelitian

Sebanyak 36 CNN ringan dilatih dari awal. Rancangan mencakup dua arah, enam kondisi dan tiga seed, masing-masing 30 epoch tetap. Tidak dilakukan seleksi checkpoint dari skor grup tujuan. Empat konvolusi diikuti pooling rata-rata dan maksimum, cabang geometri empat masukan serta classifier 21 kelas. Pelatihan memakai AdamW, laju awal 0,003, cosine decay, batch 64, label smoothing 0,03, rotasi kelipatan 90°, flip dan perubahan intensitas. Penstandardan geometri hanya memakai data sumber. Dua dari enam kondisi meniadakan geometri atau menggantinya dengan deskriptor bentuk. Empat lainnya menyilangkan sumber RGB asli atau 640 dengan faktor peredaman latar 0,35 atau 1,00. ROI 224 × 224 diperkecil menjadi 96 × 96. Semua kelas dipakai saat pelatihan, dengan Macro-F1 dan Mask mAP50–95 utama pada ID 0–17. ID 18–20 tetap ikut dalam matriks kebingungan karena salah prediksi dapat menghasilkan positif palsu.

Untuk kandidat dengan skor awal ≥0,05, LIN55 menggabungkan 0,45 kali skor sigmoid YOLO per kelas dengan 0,55 kali softmax CNN. Versi label saja memakai argmax gabungan dan mempertahankan seluruh skor asli YOLO. Semua keluaran akhir dievaluasi dengan pasangan satu-ke-satu berdasarkan IoU kotak tanpa melihat kelas. Kelas yang salah menambah kesalahan di kelas asal dan tujuan. Pada analisis statistik, 5.000 bootstrap berpasangan pada tingkat foto memakai seed 261219. Perubahan dihitung per seed classifier lalu dirata-ratakan untuk setiap sampel. Interval persentil 95% belum mencakup variasi antar-detektor, antarkelompok akuisisi dan koreksi perbandingan berganda. Kemiripan antarobjek bisa menurunkan jumlah observasi yang benar-benar independen.

**Prioritas konfirmasi.** Ulangi perbandingan sumber crop saat latih dan evaluasi di ConvNeXt-Tiny, bekukan aturan pemilihan kandidat dan bandingkan dengan YOLO26s-Seg 1280 serta YOLO26l-Seg pada seed berpasangan. Laporkan secara terpisah hasil per kelas berlubang, bertutul dan pecah. Pertahankan pembagian resmi untuk replikasi dan tambahkan uji yang menempatkan pola sangat mirip dalam grup yang sama jika identitas spesimen tidak tersedia. Data Grup A belum diproses ulang. Fold C pada Drive masih tercatat epoch 37/80. Studi ini tidak mengukur performa eksternal final.

**Sumber primer.** Tabel pendamping berasal dari eksekusi lokal. Protokol pilot dan riwayat checkpoint tersedia di [repositori penelitian](https://github.com/ediprin/coffee-bean-detection/blob/3296fd4b7741790a06b2f078566b6f5270117b87/docs/AULIYA_ROBUSTA_SNI_FREQUENCY_RESULT_2026-11-26.md). Rincian per seed, prediksi per objek, hash, metode, dan interval tersedia dalam paket HMR_Audit_BC.zip.
