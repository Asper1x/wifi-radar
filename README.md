# Wi-Fi CSI Radar

Snímanie prítomnosti, pohybu a 2D/3D lokalizácie osôb v miestnosti v reálnom čase pomocou **2,4 GHz Wi-Fi Channel State Information (CSI)** na **Raspberry Pi 4B** a **Raspberry Pi Pico 2 W**.

## Ako to funguje

1. **Vysielač (`pico/main.py`):** Raspberry Pi Pico 2 W nepretržite vysiela 2,4 GHz OFDM Wi-Fi pakety.
2. **Prijímač a DSP (`csi_server.py`):** Raspberry Pi 4B cez **Nexmon CSI** zachytáva surové 20 MHz CSI rámce (52 aktívnych podnosných), odstraňuje zosilnenie AGC a fázový posun CFO/SFO a vykonáva:
   - **Detekciu pohybu a prítomnosti:** porovnáva odchýlku podnosných voči kalibrovanému pozadiu miestnosti.
   - **2D/3D lokalizáciu:** posiela 1 s okná CSI do neurónového modelu v čistom NumPy (`model.npz`) s 2D HMM filtrom.
3. **Trénovanie (`tools/camera_labeler.py`, `training/train_position.py`):** Voliteľné snímanie kamerou nahráva synchronizované relácie `(CSI, x, y)` do `.npz` a trénuje `model.npz`.
4. **Webové rozhranie (`static/`):** Streamuje telemetriu cez 20 Hz SSE a zobrazuje 3D miestnosť, mapu pokrytia, 3D Fresnelovu zónu a spektrogram.

## Zapnutie režimu monitora a spustenie (Raspberry Pi 4B)

### 1. Zapnutie Wi-Fi a monitorovacieho rozhrania `mon0`

```bash
sudo rfkill unblock wifi
sudo iw reg set SK
sudo systemctl stop wpa_supplicant
sudo pkill wpa_supplicant || true
sudo ifconfig wlan0 up

PHY=$(iw dev wlan0 info | awk '/wiphy/ {printf "phy%d", $2}')
sudo iw phy "$PHY" interface add mon0 type monitor
sudo ifconfig mon0 up
```

### 2. Konfigurácia Nexmon CSI (kanál 6, 20 MHz)

Nahraďte `<PICO_MAC>` MAC adresou vášho Pico 2 W (ak chcete zachytávať všetky zariadenia na kanáli, vynechajte parameter `-m`):

```bash
PARAMS=$(makecsiparams -c 6/20 -C 1 -N 1 -m <PICO_MAC>)
sudo nexutil -Iwlan0 -s500 -b -l34 -v"$PARAMS"
```

### 3. Spustenie projektu

```bash
sudo python3 csi_server.py --iface wlan0 --port 8080 --tx-macs <PICO_MAC>
```

> Ak ste v kroku 2 vynechali `-m`, spustite server bez `--tx-macs <PICO_MAC>`.

Potom otvorte `http://<ip-raspberry-pi>:8080` v prehliadači.

## Spustenie v simulátore (bez Raspberry Pi)

```bash
python3 csi_server.py --sim
```

Otvorte `http://127.0.0.1:8080` v prehliadači.
