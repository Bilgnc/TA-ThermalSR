# Config yang diarsipkan — 2026-11-25

Config aktif ada di `configs/` (tujuh berkas): `exp_001`…`exp_004` dan
`cmp_ee4c_{edsr,espcn,vdsr}` — yang terakhir adalah konfigurasi pembanding
final yang angkanya dilaporkan di Bab IV.

Berkas di folder ini disimpan agar riwayat percobaan resep tetap dapat
ditelusuri, termasuk yang **gagal**. Lihat
`docs/perbandingan_arsitektur_EE_20261118.md` untuk narasinya.

| Config | Keterangan |
|---|---|
| `cmp_edsr.yaml` | dataset lama (Landsat 9) |
| `cmp_espcn.yaml` | dataset lama (Landsat 9) |
| `cmp_vdsr.yaml` | dataset lama (Landsat 9) |
| `cmp_ee_edsr.yaml` | percobaan EE pertama, resep lama |
| `cmp_ee_espcn.yaml` | percobaan EE pertama, resep lama |
| `cmp_ee_vdsr.yaml` | percobaan EE pertama, resep lama |
| `cmp_ee4_edsr.yaml` | lr 5e-4 tanpa clipping — EDSR DIVERGEN (PSNR 18,7 dB) |
| `cmp_ee4_espcn.yaml` | lr 5e-4 tanpa clipping |
| `cmp_ee4b_edsr.yaml` | lr 1e-4 tanpa clipping — masih tidak stabil |
| `cmp_ee4b_espcn.yaml` | lr 1e-4 tanpa clipping |
| `cmp_ee50_edsr.yaml` | probe 50 epoch; hasil dilaporkan di docs/perbandingan_arsitektur_EE_20261118.md |
| `cmp_ee50_espcn.yaml` | probe 50 epoch |

Total: **12** config.

## Mengapa dipisahkan

`cmp_ee4_edsr.yaml` (divergen, PSNR 18,7 dB) dan `cmp_ee4c_edsr.yaml`
(berhasil, 54,285 dB) berbeda **satu huruf** di nama tetapi hasilnya
terpaut 35 dB. Menaruh keduanya berdampingan di `configs/` mengundang
salah pakai.
