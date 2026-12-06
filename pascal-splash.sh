#!/bin/bash
# pascal's console screensaver. Runs on tty1 in place of the plain getty prompt
# (getty@tty1 override). pascal-screen.py draws pixels straight onto /dev/fb0;
# a keypress (or a crash) hands off to the real login.
/usr/bin/python3 /usr/local/bin/pascal-screen.py 2>>/var/log/pascal-screen.log
# put tty1 back in text mode whatever happened (KDSETMODE KD_TEXT)
/usr/bin/python3 -c "import fcntl; fcntl.ioctl(0, 0x4B3A, 0)" 2>/dev/null
clear
exec /sbin/agetty -o '-p -- \u' --noclear - "${TERM}"
