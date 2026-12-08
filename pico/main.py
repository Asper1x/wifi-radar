import network
import socket
import time
from machine import Pin

try:
    import rp2
except ImportError:
    rp2 = None


WIFI_SSID = "picotest"
WIFI_PASS = "boob1122"
COUNTRY_CODE = "SK"
TX_INTERVAL_MS = 10
TARGET_PORT = 9999

PM_NONE = getattr(network.WLAN, "PM_NONE", 0xA11140)
led = Pin("LED", Pin.OUT)


def disable_power_save(wlan):
    try:
        wlan.config(pm=PM_NONE)
    except Exception:
        pass


def scan_for_target(sta, ssid):

    target_bytes = ssid.encode("utf-8")
    best_ch = None
    best_rssi = -127
    try:
        nets = sta.scan()
        for entry in nets:

            if entry[0] == target_bytes and entry[3] > best_rssi:
                best_ch = entry[2]
                best_rssi = entry[3]
    except Exception:
        pass
    return best_ch, (best_rssi if best_ch is not None else None)


def get_channel(sta, fallback_ch):
    try:
        ch = sta.config("channel")
        if isinstance(ch, int) and 1 <= ch <= 14:
            return ch
    except Exception:
        pass
    return fallback_ch


def connect_wifi(sta):


    try:
        ap = network.WLAN(network.AP_IF)
        ap.active(False)
    except Exception:
        pass

    if rp2 is not None:
        try:
            rp2.country(COUNTRY_CODE)
        except Exception:
            pass

    sta.active(False)
    time.sleep_ms(150)
    sta.active(True)
    disable_power_save(sta)

    while True:
        print("\n[SCAN] Searching for '{}' on 2.4 GHz...".format(WIFI_SSID))
        ch_scan, rssi_scan = scan_for_target(sta, WIFI_SSID)

        if ch_scan is None:
            print("[WARN] Network '{}' not visible on 2.4 GHz!".format(WIFI_SSID))
            print("       Check your hotspot settings: ensure 2.4 GHz band is enabled.")
            print("       Retrying in 3 s...")
            for _ in range(6):
                led.toggle()
                time.sleep_ms(500)
            continue

        print("[OK] Found '{}' on channel {} (RSSI {} dBm). Connecting...".format(
            WIFI_SSID, ch_scan, rssi_scan
        ))

        try:
            sta.disconnect()
        except Exception:
            pass
        time.sleep_ms(100)

        sta.connect(WIFI_SSID, WIFI_PASS)


        connected = False
        for _ in range(75):
            if sta.isconnected():
                connected = True
                break
            led.toggle()
            time.sleep_ms(200)

        if not connected:
            status = sta.status()
            print("[ERROR] Connection failed (status={}). Check the password; retrying...".format(status))
            time.sleep_ms(1500)
            continue


        disable_power_save(sta)

        ip, _mask, gw, _dns = sta.ifconfig()
        mac_bytes = sta.config("mac")
        mac_str = ":".join("{:02x}".format(b) for b in mac_bytes)
        channel = get_channel(sta, ch_scan)
        try:
            live_rssi = sta.status("rssi")
        except Exception:
            live_rssi = rssi_scan

        print("=" * 58)
        print("  PICO 2 W — STA CSI BEACON (100 Hz, NO POWER SAVE)")
        print("  Access Point  : {}".format(WIFI_SSID))
        print("  Wi-Fi Channel : {} (2.4 GHz, 20 MHz)".format(channel))
        print("  Pico 2 W IP   : {}  ->  Gateway: {}".format(ip, gw))
        print("  STA MAC Addr  : {}".format(mac_str))
        print("  Signal (RSSI) : {} dBm".format(live_rssi))
        print("-" * 58)
        print("  Run on Raspberry Pi 4B:")
        print("  sudo ~/wifi-csi-radar/start_radar.sh {} {}".format(channel, mac_str))
        print("=" * 58)
        return gw, mac_str, channel


def main():
    sta = network.WLAN(network.STA_IF)
    payload = b"PICO2W_CSI_OFDM_" + (b"X" * 48)

    while True:
        gw_ip, _mac_str, _channel = connect_wifi(sta)

        tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        target = (gw_ip, TARGET_PORT)

        pkt_count = 0
        err_streak = 0
        next_tx = time.ticks_ms()
        last_stat_ms = next_tx
        stat_pkts = 0

        try:
            while True:
                now = time.ticks_ms()
                diff = time.ticks_diff(next_tx, now)

                if diff <= 0:
                    try:
                        tx_sock.sendto(payload, target)
                        pkt_count += 1
                        stat_pkts += 1
                        err_streak = 0
                        if pkt_count % 25 == 0:
                            led.toggle()
                    except OSError:
                        err_streak += 1
                        time.sleep_ms(12)
                        if err_streak >= 15:
                            print("[WARN] Too many socket errors, reconnecting...")
                            break


                    next_tx = time.ticks_add(next_tx, TX_INTERVAL_MS)
                    if time.ticks_diff(now, next_tx) > 50:
                        next_tx = time.ticks_add(now, TX_INTERVAL_MS)


                    if pkt_count % 100 == 0:
                        if not sta.isconnected():
                            print("[WARN] Connection to '{}' lost. Reconnecting...".format(WIFI_SSID))
                            break


                    elapsed = time.ticks_diff(now, last_stat_ms)
                    if elapsed >= 5000:
                        hz = (stat_pkts * 1000.0) / elapsed
                        print("[TX] Steady stream to {}: {:.1f} Hz (total {})".format(
                            gw_ip, hz, pkt_count
                        ))
                        last_stat_ms = now
                        stat_pkts = 0
                else:
                    if diff > 2:
                        time.sleep_ms(diff - 1)
                    else:
                        time.sleep_us(500)
        finally:
            try:
                tx_sock.close()
            except Exception:
                pass
            time.sleep_ms(300)


if __name__ == "__main__":
    main()
