# Chatbot Geometric

Satu episode memuat scene MuJoCo, memberi goal dan observasi awal ke LLM sekali, lalu menjalankan daftar aksi dalam urutan yang dikirim. Robot mengambil joint state terbaru untuk setiap fase. IK mencari konfigurasi target dan OMPL RRTConnect mencari lintasan sebelum sim menjalankannya. Aksi yang gagal dicatat dan antrean berlanjut. Evaluator memeriksa keadaan akhir.

Pipeline ini dikembangkan dari [RobotResearch](https://github.com/azkahaf/RobotResearch/tree/11b74baf4c70f5a4c2dad8554e40a1cde61ce9b9). Lisensi asli tersedia di [LICENSE](LICENSE), dan aset ALOHA menyertakan [lisensi modelnya](models/aloha/LICENSE).

## Jalankan dari PowerShell

Isi `LLM_API_KEY` dan `LLM_MODEL` di `.env`. `LLM_PROVIDER` menerima `openai` atau `anthropic`. Untuk layanan yang kompatibel dengan OpenAI, pilih `openai` dan isi `LLM_BASE_URL` bila perlu. `.env` diabaikan Git.

```powershell
wsl.exe --exec sh -c 'exec "$HOME/.venvs/chatbot-geometric/bin/python" chatbot.py "$@"' -- tidy
```

Ganti `tidy` dengan task yang diinginkan. `--detailed` memakai prompt yang menjelaskan batasan task. `--seed 0` memilih layout tertentu dan `--viewer` membuka MuJoCo bila WSL memiliki dukungan GUI.

| Task | Tujuan |
|---|---|
| `tidy` | Susun enam gelas ke kotak sesuai warna. |
| `stack` | Susun semua balok menjadi satu tower menurut lebar. |
| `shelf` | Isi rak dengan satu lengan. |
| `dualshelf` | Isi rak dengan dua lengan dan transfer melalui `staging`. |
| `tidyshelf` | Rapikan isi rak dan pakai `table` sebagai tempat sementara. |
| `footprint` | Pilih dua dari lima blok dengan footprint yang cocok. |

Jika virtual environment belum tersedia di Linux atau WSL, buat dari direktori repo dan pasang dependensinya.

```bash
python3 -m venv "$HOME/.venvs/chatbot-geometric"
"$HOME/.venvs/chatbot-geometric/bin/python" -m pip install -r requirements.txt
```

## Coba tanpa API key

```powershell
wsl.exe --exec sh -c 'exec "$HOME/.venvs/chatbot-geometric/bin/python" chatbot.py "$@"' -- tidy --observe
wsl.exe --exec sh -c 'exec "$HOME/.venvs/chatbot-geometric/bin/python" chatbot.py "$@"' -- tidy --plan plans/tidy-full.json --viewer
```

`--observe` menampilkan JSON observasi yang dikirim dalam system message. Tambahkan `--detailed` untuk melihat goal versi detail. Struktur JSON berisi `task_id`, `goal`, `step`, `max_steps`, `held_object`, `robot.arms`, `objects`, `regions`, dan `action_vocabulary`. User message memuat `Goal:` dan instruksi untuk menyusun satu rencana JSON lengkap. Properti region seperti warna sel dan deskripsi lokasi parkir disertakan di system message sebelum JSON observasi.

`plans/tidy-full.json` menyusun keenam gelas pada layout bawaan dengan sembilan aksi, termasuk tiga transfer lewat `staging`. Untuk demo satu aksi, gunakan `plans/tidy-demo.json`. Pindah ke jendela **MuJoCo** lewat `Alt+Tab` jika PowerShell menutupinya. Fase gerak tampil di terminal, dan jendela tetap terbuka setelah hasil disimpan. Tutup jendela MuJoCo untuk kembali ke PowerShell. Untuk menjalankan di terminal saja, hapus `--viewer`.

`--plan` menerima daftar aksi dengan format berikut. Pilih ID dari hasil `--observe` dengan seed yang sama. Aksi valid setelah batas `max_steps` dicatat sebagai `max_steps_exceeded`.

```json
[
  {"action": "pick-and-place", "object": "glass_orange", "region": "B", "arm": "left"}
]
```

Laporan JSON per episode masuk ke `results/`. Laporan memuat aksi yang ditolak, status query IK dan OMPL, panjang lintasan joint dan TCP, clearance, SPARC, failure attempt ratio, dan keberhasilan task.

## Struktur kode

| Bagian | Tanggung jawab |
|---|---|
| `chatbot.py` | Membaca argumen, memilih sumber rencana, dan menyimpan laporan. |
| `observation.py` | Membentuk JSON observasi awal dari snapshot scene. |
| `symbolic.py` dan `pipeline.py` | Memvalidasi aksi JSON dan menjalankan satu episode sesuai urutan rencana. |
| `llm.py` | Menyesuaikan format permintaan dan balasan untuk setiap penyedia. |
| `robot/tasks.py` | Mendaftarkan task yang bisa dipilih dari CLI. |
| `robot/simulation.py`, `robot/tabletop.py`, dan `robot/shelves.py` | Mengelola scene MuJoCo serta aturan dan evaluasi tiap task. |
| `robot/controller.py`, `robot/shelf_motion.py`, dan `robot/actuation.py` | Menyusun fase gerak dan menjalankan lintasan dari motion planner. |
| `metrics/` | Mengukur lintasan dan menghasilkan ringkasan episode. |

Untuk menambah task, buat adaptor scene yang menyediakan observasi, eksekusi satu aksi, dan evaluasi. Daftarkan adaptor di `robot/tasks.py`. Untuk menambah penyedia LLM, daftarkan formatter permintaan dan pembaca balasan di `llm.py`. Uji lokal dapat dijalankan dengan `python -m pytest -q` dari root repo di environment yang memiliki `pytest`.
