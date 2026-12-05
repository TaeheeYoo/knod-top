#!/bin/sh
# install-deps.sh: what knod-top needs, on Debian/Ubuntu, Fedora/RHEL,
# Arch or openSUSE - python3 with curses and the terminfo for 256 colours -
# then a check that it can run here: root, debugfs mounted, an AMD GPU.
set -e

need() { command -v "$1" >/dev/null 2>&1; }

if [ "$(id -u)" != 0 ]; then
	echo "install-deps.sh: run as root (sudo $0)" >&2
	exit 1
fi

if need apt-get; then
	apt-get update -qq
	apt-get install -y python3 ncurses-base ncurses-term
elif need dnf; then
	dnf install -y python3 ncurses ncurses-term
elif need yum; then
	yum install -y python3 ncurses
elif need pacman; then
	pacman -S --needed --noconfirm python ncurses
elif need zypper; then
	zypper --non-interactive install python3 python3-curses terminfo
else
	echo "install-deps.sh: no apt, dnf, yum, pacman or zypper; install python3" \
	     "(with curses) and ncurses terminfo by hand" >&2
	exit 1
fi

python3 -c 'import curses, ctypes, fcntl' ||
	{ echo "python3 has no curses module" >&2; exit 1; }

if ! grep -qs ' /sys/kernel/debug ' /proc/mounts; then
	mount -t debugfs none /sys/kernel/debug &&
		echo "debugfs mounted on /sys/kernel/debug"
fi
ls /sys/kernel/debug/dri/*/amdgpu_wave >/dev/null 2>&1 ||
	echo "warning: no amdgpu_wave in debugfs: amdgpu not loaded, or its debugfs" \
	     "is off - waves and GRBM will not show"
grep -qsl 0x1002 /sys/class/drm/card*/device/vendor ||
	echo "warning: no AMD GPU found"
infocmp xterm-256color >/dev/null 2>&1 ||
	echo "warning: no xterm-256color terminfo: colours fall back to bars"

echo "ready: sudo ./knod_top.py"
