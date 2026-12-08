# Panduan Presentasi Mahasiswa (`PRESENTATION_GUIDE.md`)

## Ringkasan Poin Penjelasan
1. **Tujuan & Dataset**: Mendemonstrasikan rantai pengolahan sinyal SPS (konvolusi, filter, DFT/FFT, PSD) serta kompensasi drift antar-batch (Desember 2021 vs April 2022, 14 gas, 419 berkas) menggunakan Python sebagai backend DSP dan Rust sebagai GUI.
2. **Temuan Audit**: 1 berkas dieksklusi karena saturasi `-5000` sepanjang 1.204 sampel; 67 grup duplikasi SHA-256 ditemukan dan dipisahkan pada CV; rata-rata 11,41% sampel gas mengalami *sample-and-hold*.
3. **Alasan Memilih Filter**: Median (`w=5`) menghapus spike impulsif tanpa mengaburkan tepi, dilanjutkan Savitzky–Golay (`w=21, p=2`) yang menjaga puncak dan kemiringan respons gas lebih baik daripada Moving Average.
4. **Konvolusi vs Perkalian**: Perkalian pointwise beroperasi pada indeks waktu yang sama ($y[n]=x[n]z[n]$), sedangkan konvolusi menjumlahkan kontribusi kernel tergeser ($y[n]=\sum h[k]x[n-k]$) yang memodelkan sistem LTI.
5. **DFT vs FFT**: Transformasi matematisnya identik; FFT radix-2 menurunkan kompleksitas dari $O(N^2)$ ke $O(N\log_2 N)$. *Zero padding* hanya merapatkan jarak bin, bukan resolusi fisik $\Delta f = f_s/N$.
6. **Drift Intra-Rekaman vs Antar-Batch**: Filter lolos-tinggi hanya membuang tren lambat dalam satu rekaman, sedangkan drift antar-bulan mengubah sensitivitas antar-rekaman sehingga butuh kalibrasi gas referensi.
7. **Arsitektur**: Python dipilih untuk seluruh komputasi ilmiah sesuai instruksi dosen; Rust (`eframe`/`egui` karena Qt 6 tidak terpasang) dipilih sebagai GUI native yang responsif dan non-blocking.

## 20 Pertanyaan & Jawaban Ujian / Demo Dosen
1. **Q: Mengapa kolom `Class_test.py` slicing `5:51` berjumlah 46, padahal `readme.txt` menyebut 41 sensor (37 gas + 4 lingkungan)?**  
   A: Berkas mentah memiliki 46 kolom numerik (`E01–E07` dan `G01–G39`), dengan `E03` selalu bernilai `0.0`. Perbedaan antara jumlah kanal akuisisi (46) dan deskripsi perangkat keras di `readme.txt` (41) telah diaudit dan didokumentasikan di `DATA_DICTIONARY.md` tanpa mengarang tipe sensor.
2. **Q: Mengapa `20220429-yiquan-100ppm-5` dieksklusi sedangkan `20220415-yichun-30ppm-3` tetap dipertahankan?**  
   A: `20220429-yiquan-100ppm-5` mengalami saturasi `-5000` selama 1.204 sampel mulai `t=250` (merusak fase paparan `P15`), sedangkan `20220415-yichun-30ppm-3` hanya mengalami saturasi di fase pemulihan `P18` (`t=1140`), sehingga fase baseline dan paparannya masih utuh.
3. **Q: Bagaimana Anda membedakan nilai negatif sah dengan kode gangguan `-5000`?**  
   A: Kami mendeteksi nilai di sekitar `-5000 ± 1` secara spesifik, bukan menghapus semua nilai negatif (karena beberapa kanal seperti `G08`, `G09`, `G22`, `G32` memang memiliki nilai dasar negatif yang sah).
4. **Q: Apa dampak 67 grup duplikasi SHA-256 jika memakai K-Fold biasa?**  
   A: Salinan identik akan masuk ke *train* dan *test* sekaligus (*data leakage*), menggelembungkan akurasi secara semu. Kami mengatasinya dengan `StratifiedGroupKFold` berbasis `duplicate_group`.
5. **Q: Mengapa tidak menggunakan Moving Average panjang (mis. M=41) untuk semua sinyal?**  
   A: MA panjang melebarkan tepi langkah dan mereduksi tinggi puncak; pada data e-nose, waktu naik dan amplitudo puncak adalah fitur pembeda gas.
6. **Q: Kapan filter Hampel bisa gagal?**  
   A: Di dekat perubahan langkah besar (mis. transisi paparan), separuh jendela berada di atas dan separuh di bawah sehingga `MAD` membengkak dan spike lolos.
7. **Q: Mengapa `median` dan `hampel` tidak menampilkan grafik respons frekuensi di GUI?**  
   A: Keduanya adalah filter non-linear sehingga tidak memiliki fungsi alih LTI $H(e^{j\omega})$.
8. **Q: Apa perbedaan `sosfilt` dan `sosfiltfilt` pada Butterworth?**  
   A: `sosfilt` bersifat kausal (dapat real-time tetapi menggeser puncak ke belakang), sedangkan `sosfiltfilt` memfilter maju-mundur (*zero-phase*, hanya untuk analisis *offline*).
9. **Q: Apa fungsi `filter()` pada `Class_test.py` asli?**  
   A: Kode asli membuang nilai min dan max dari 5 sampel lalu merata-ratakan 3 sisanya—itu adalah *trimmed mean* kausal, bukan median murni.
10. **Q: Apakah *zero padding* FFT meningkatkan resolusi frekuensi?**  
    A: Tidak. Resolusi fisik tetap $\Delta f = f_s/N$; *zero padding* hanya menginterpolasi spektrum pada grid yang lebih rapat $\Delta f_{\text{bin}} = f_s/N_{\text{FFT}}$.
11. **Q: Mengapa DC dan Nyquist tidak dikali 2 pada spektrum amplitudo satu sisi?**  
    A: Karena keduanya hanya muncul satu kali pada spektrum dua sisi DFT, berbeda dengan frekuensi interior yang memiliki pasangan konjugat kompleks.
12. **Q: Apa bukti bahwa *sample-and-hold* memengaruhi spektrum?**  
    A: Sekitar 11,4% pasangan sampel gas berurutan identik; secara teori, penahanan $L$ sampel mengalikan spektrum dengan fungsi $\text{sinc}$ yang meredam frekuensi tinggi.
13. **Q: Mengapa fitur diekstrak per rekaman, bukan per baris waktu?**  
    A: Satu rekaman (1.454 detik) mewakili satu eksperimen pengukuran gas; baris waktu yang berurutan sangat berkorelasi dan bukan sampel independen.
14. **Q: Apakah nilai Silhouette tinggi berarti sensor bekerja lebih baik?**  
    A: Tidak. Di sini kelompoknya adalah Batch 1 vs Batch 2 untuk bahan kimia yang sama; Silhouette tinggi justru menandakan pemisahan antar-batch (drift) yang besar.
15. **Q: Mengapa `Ethanol` (`yichun`) terpilih sebagai referensi terbaik di protokol kalibrasi Anda?**  
    A: Dari subset kalibrasi `(Source + Target Cal)`, `Ethanol` memiliki Silhouette antar-batch terendah (`0,1733`), artinya responsnya paling stabil antar-batch.
16. **Q: Bagaimana Anda memastikan tidak ada kebocoran data pada kompensasi drift?**  
    A: Batch 2 dibagi lebih dulu menjadi `target_cal` ($n=84$) dan `target_eval` ($n=125$). Pemilihan gas referensi dan estimasi rasio hanya memakai `Source + Target Cal`, lalu diuji pada `Target Eval`.
17. **Q: Mengapa akurasi LDA turun setelah kompensasi rasio (`17,6% -> 9,6%`), sedangkan k-NN naik (`35,2% -> 44,8%`)?**  
    A: Penskalaan rasio dari satu gas referensi dapat memperbesar ragam fitur berata-rata kecil sehingga mendistorsi matriks kovarians LDA, sementara k-NN berbasis jarak terbantu penyelarasan skala fitur utama; koreksi `affine` lebih cocok untuk LDA (`27,2%`).
18. **Q: Mengapa Rust tidak dipakai untuk menghitung FFT atau filter?**  
    A: Instruksi khusus dosen mewajibkan seluruh algoritma pengolahan sinyal dan analisis data dikerjakan dengan Python, sedangkan Rust khusus sebagai GUI.
19. **Q: Mengapa GUI Rust memakai `eframe`/`egui` bukan Qt/QML (`cxx-qt`)?**  
    A: Pemeriksaan sistem menunjukkan Qt 6 Developer (`qmake`) tidak terpasang di Windows ini; sesuai panduan Bab E, `eframe`/`egui` dipilih sebagai alternatif native yang kompatibel dan terdokumentasi.
20. **Q: Bagaimana mencegah GUI freeze saat Python menghitung PCA atau klasifikasi?**  
    A: Komunikasi JSON *stdin/stdout* dijalankan pada *worker thread* latar belakang Rust melalui kanal `mpsc` asinkron.
