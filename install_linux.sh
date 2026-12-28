#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== KlipTakt Linux Kurulum / Setup ==="

# 1. Check python3
if ! command -v python3 >/dev/null 2>&1; then
    echo "[HATA] python3 bulunamadÄ±. Kurmak iÃ§in:"
    echo "  Debian/Ubuntu: sudo apt update && sudo apt install -y python3 python3-venv python3-pip"
    echo "  Fedora:        sudo dnf install -y python3 python3-pip"
    echo "  Arch:          sudo pacman -S --needed python"
    exit 1
fi

# 2. Check ffmpeg & ffprobe
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "[HATA] ffmpeg / ffprobe bulunamadÄ±. Kurmak iÃ§in:"
    echo "  Debian/Ubuntu: sudo apt update && sudo apt install -y ffmpeg"
    echo "  Fedora:        sudo dnf install -y ffmpeg"
    echo "  Arch:          sudo pacman -S --needed ffmpeg"
    exit 1
fi

# 3. Create .venv & install Python dependencies
if [ ! -d ".venv" ]; then
    echo "[*] Sanal ortam (.venv) oluÅŸturuluyor..."
    python3 -m venv .venv
fi

echo "[*] Python baÄŸÄ±mlÄ±lÄ±klarÄ± kuruluyor (requirements.txt)..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 4. Qt / PySide6 system library note
echo ""
echo "[NOT] PySide6 (Qt6) GUI baÅŸlatÄ±lÄ±rken 'xcb' veya 'libGL' hatasÄ± alÄ±rsanÄ±z sistem paketlerini kurun:"
echo "  Debian/Ubuntu: sudo apt install -y libxcb-cursor0 libgl1 libxkbcommon-x11-0 libegl1"
echo "  Fedora:        sudo dnf install -y xcb-util-cursor mesa-libGL libxkbcommon-x11"
echo "  Arch:          sudo pacman -S --needed xcb-util-cursor libglvnd libxkbcommon-x11"

# 5. Ollama status check (informational, non-blocking)
echo ""
if command -v ollama >/dev/null 2>&1 || [ -x "/usr/local/bin/ollama" ] || [ -x "/usr/bin/ollama" ]; then
    echo "[OK] Ollama kurulu gÃ¶rÃ¼nÃ¼yor. Lokal AI iÃ§in 'ollama serve' servisinin Ã§alÄ±ÅŸtÄ±ÄŸÄ±ndan emin olun."
else
    echo "[BÄ°LGÄ°] Ollama bulunamadÄ± (isteÄŸe baÄŸlÄ±). Lokal AI iÃ§in: curl -fsSL https://ollama.com/install.sh | sh"
fi

echo ""
echo "Kurulum tamamlandÄ±! BaÅŸlatmak iÃ§in: ./run_linux.sh"
