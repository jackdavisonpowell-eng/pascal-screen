# pascal-screen

A yellow pixel screensaver for a headless Linux box's console monitor: an animated
Pascal's triangle, C(n, k) mod m, drawn straight onto `/dev/fb0`. A wipe rebuilds it
for a new modulus every 40 seconds; pulses run down the rows faster while the GPUs work.
The left column spells out one row of the triangle and lists each GPU with temp, power,
load and the systemd services using it. Any key hands off to the normal login.

![preview](preview.png)

## Install (Debian 12)

    sudo apt install python3-numpy python3-pil fonts-ibm-plex fonts-jetbrains-mono
    sudo install -m 755 pascal-screen.py pascal-splash.sh /usr/local/bin/
    sudo install -Dm 644 override.conf /etc/systemd/system/getty@tty1.service.d/override.conf
    sudo systemctl daemon-reload && sudo systemctl restart getty@tty1

`pascal-screen.py --png out.png` renders one frame without a monitor; `--bench` times it.
Laid out for 1920x1080.
