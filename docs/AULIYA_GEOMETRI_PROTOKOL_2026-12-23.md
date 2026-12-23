# Peran ukuran relatif dalam klasifikasi ulang ROI v2

Analisis ini dirancang setelah mengetahui hasil awal Grup A dan validasi Fold A. Statusnya eksploratif. Lakukan semua perbandingan pada proposal tetap dari T1_HAAR (Haar + MASK2) dengan ISO, NMS lintas kelas, citra 640, ambang kandidat 0,05, fusi 45% skor YOLO dan 55% peluang ROI, ambang operasi 0,25 serta IoU kotak 0,50. Periksa kesesuaian peluang dan hasil awal dengan studi silang. Gunakan seed 0, 1 dan 2. Tidak ada pemilihan seed, ambang, bobot fusi atau epoch berdasarkan Grup A.

## Intervensi pada model yang sudah dilatih

Pertahankan semua bobot dan piksel. Ubah hanya ukuran yang dilaporkan pada jalur geometri, secara terpisah memakai faktor 2/3 dan 3/2 untuk kedua sisi dan kuadrat faktor untuk luas. Pertahankan rasio aspek. Faktor tersebut merupakan uji sensitivitas simetris pada skala log yang mendekati perbedaan median V1 dan V2 yang telah diketahui. Kontrol tambahan mengganti keluaran cabang geometri dengan rerata latih dan mengacak empat masukan sebagai satu vektor di antara kandidat dalam split yang sama. Setiap perubahan merupakan pemeriksaan ketergantungan model. Tidak ada perubahan ukuran gambar fisik. Periksa pula variasi V1 dan V2.

## Pelatihan ulang terkontrol

Bekukan masing-masing dari tiga encoder ConvNeXt-Tiny ROI v2 terlatih. Ekstrak fitur dari 2.130 potongan acuan latih B+C dan dari kandidat detektor di validasi dan Grup A. Gunakan kepala dengan arsitektur dan inisialisasi berpasangan, geometri empat dimensi yang diproses jaringan kecil dan fitur visual 768 dimensi. Latih ulang cabang geometri dan kepala keputusan dengan ketentuan tetap.

- REL memakai empat masukan semula. CONST memakai vektor konstan, sehingga geometri tidak bervariasi menurut objek. ASPECT mempertahankan rasio sisi tanpa informasi ukuran absolut relatif terhadap foto, dengan mengganti panjang geometrik rata-rata oleh nilai tetap. JITTER mengubah skala geometri saat latih dengan faktor log-uniform 2/3 sampai 3/2. Tambahkan kontrol PERM, geometri diacak ulang antarsampel saat latih dan dipakai seperti biasa saat inferensi.
- Seluruh varian menggunakan urutan minibatch dan dropout yang dipasangkan, optimasi AdamW, laju awal 0,0002, peluruhan bobot 0,02, annealing kosinus sampai 0,000001, dropout 0,30 dan focal loss dengan bobot kelas dari latih, gamma 1,5 dan penghalusan 0,03. Gunakan 25 epoch dengan batch 32. Ambil epoch terakhir. Tidak ada augmentasi piksel pada fitur yang dibekukan.
- Ukuran utama adalah selisih Macro-F1 dan jumlah benar 18 kelas dari CONST terhadap REL per seed pada Grup A serta pemeriksaan dampaknya pada B+C. Laporkan juga mask mAP, benar pada objek normal, lokal dan lubang, salah label serta prediksi tambahan. Hitung berapa keputusan yang berubah pada kotak awal dengan skor tetap. Laporkan rentang antar-seed. Karena satu detektor dan uji yang sudah terbuka, jangan menganggap pengulangan ini sebagai tiga replikasi detektor independen.

## Perluasan diagnostik sesudah melihat distribusi ukuran

Sebelum memeriksa hasil pencocokan, tentukan tiga batas rasio sisi panjang 1,05, 1,10 dan 1,20. Pakai 1,10 sebagai ringkasan dan laporkan ketiganya. Pasangkan anotasi V1 dan V2 satu lawan satu tanpa penggantian dalam kelas 0–17 yang sama. Maksimalkan jumlah pasangan terlebih dahulu lalu minimalkan selisih absolut log ukuran. Ukuran berasal dari kotak poligon asli pada skala citra 640. Gunakan seluruh anotasi tanpa menyaring atas keberhasilan deteksi. Periksa jumlah pasangan, cakupan kelas serta sisa ketidakseimbangan ukuran. Ini analisis observasional pada irisan distribusi. Pemilihan dua ekor distribusi yang berbeda tidak mengidentifikasi efek kausal skala.

## Pemeriksaan tambahan untuk interpretasi

Setelah melihat sensitivitas awal, hitung ulang kontrol resolusi 19 Desember hanya bila ketiga matriks kebingungan acuan dan statistik tiap foto sama dengan keluaran baru pada B+C. Kontrol mengganti rincian piksel melalui masukan 640 sebelum pemotongan. Ini berbeda dari intervensi pada vektor ukuran saja. Hitung selisih Macro-F1 beserta rentang deskriptif pembobotan eksponensial 5.000 kali pada 71 blok.

Tambahkan audit peringkat pada objek yang dipasangkan oleh YOLO pada skor 0,25 dan IoU kotak 0,50. Gunakan seluruh 21 label ketika mengurutkan skor dan ukur cakupan top-1, top-2, top-3 dan top-5 pada kelas acuan 0–17, normal, lubang dan variasi foto. Laporkan pertukaran keputusan antara ROI dan fusi pada objek yang sama. Audit peringkat tidak mengubah bobot model atau aturan fusi.
