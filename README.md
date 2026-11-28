# pet-skin-detector

## Inference API lokal

Jalankan perintah dari root project. FastAPI memuat ketiga checkpoint sekali
saat startup dan menjalankan inference di CPU.

| Artefak | Kegunaan |
| --- | --- |
| `models/classification/best_model.keras` | Klasifikasi foto |
| `models/detection/weights/best.pt` | Deteksi lokasi lesi |
| `models/segmentation/best_unet.keras` | Mask lesi |
| `backend/class_names.json` | Urutan kelas sesuai training |

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Jika environment belum memiliki dependencies, instal dengan
`python -m pip install -r requirements.txt` dari environment tersebut.

Buka `http://localhost:8000/docs` atau kirim foto sampel.

```powershell
curl.exe -F "file=@pet_0591.jpg" http://localhost:8000/api/predict
```

## Integrasi app

Kirim `POST /api/predict` sebagai `multipart/form-data` dengan field `file`
berisi JPEG atau PNG maksimal 8 MiB.

```javascript
async function predictPetPhoto(file, apiBaseUrl) {
  const form = new FormData();
  form.append("file", file);

  const response = await fetch(`${apiBaseUrl}/api/predict`, { method: "POST", body: form });
  if (!response.ok) {
    const { detail } = await response.json();
    throw new Error(typeof detail === "string" ? detail : `HTTP ${response.status}`);
  }
  return response.json();
}
```

- `classification` berisi label teratas, confidence, dan skor per kelas.
- `detection` berisi jumlah lesi dan bounding box dalam piksel. Gunakan dimensi
  pada field `image` untuk menyesuaikan skala box dengan foto yang ditampilkan.
- `segmentation` berisi luas relatif pada foto dan PNG mask dalam base64.
  Untuk overlay, dekode PNG dan sesuaikan ukurannya dengan foto yang ditampilkan.
  Area putih menunjukkan piksel yang diprediksi sebagai lesi.
- `GET /health` dapat dipakai untuk mengecek apakah API siap menerima request.

Aplikasi Android memakai `http://10.0.2.2:8000/` pada emulator. Untuk HP,
jalankan perintah berikut dari repo Android dengan IP Wi-Fi komputer yang
menjalankan FastAPI, lalu pilih foto dan tekan **Analyze image**.

```powershell
.\gradlew.bat "-PpredictionBaseUrl=http://192.168.1.10:8000/" :app:installDebug
```

Gunakan `http://localhost:8000` untuk app di laptop yang sama. Untuk HP di Wi-Fi
yang sama, gunakan `http://IP-LAN-LAPTOP:8000`. Untuk browser dengan frontend dan
API di origin berbeda, gunakan proxy pada origin frontend atau izinkan origin
frontend melalui konfigurasi CORS FastAPI.

Hosting lokal tidak memerlukan biaya layanan. Jika perlu deploy ke server
internet, sertakan empat artefak di tabel dalam direktori deployment.
