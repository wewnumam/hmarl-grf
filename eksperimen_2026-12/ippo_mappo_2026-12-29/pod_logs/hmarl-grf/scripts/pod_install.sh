#!/bin/bash
# Instalasi stack GRF/HMARL di pod CPU (tanpa docker, python3 distro).
set -x
export DEBIAN_FRONTEND=noninteractive

echo "=== [1/5] apt ==="
apt-get update -y
apt-get install -y --no-install-recommends \
  git cmake build-essential pkg-config \
  libgl1-mesa-dev libsdl2-dev libsdl2-image-dev libsdl2-ttf-dev libsdl2-gfx-dev libsdl2-mixer-dev \
  libboost-all-dev libdirectfb-dev \
  python3-dev python3-pip python3-psutil curl ca-certificates

echo "=== [2/5] pip dasar ==="
python3 -m pip install -U "pip==24.0" "setuptools<70" wheel
python3 -m pip install "numpy<2" psutil absl-py gym==0.26.2
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu

echo "=== [3/5] sdist gfootball ==="
mkdir -p /root/gf && cd /root/gf
python3 -m pip download --no-binary :all: --no-deps "gfootball==2.10.2" -d /root/gf

echo "=== [4/5] patch parallelism + build ==="
cd /root/gf && tar xzf gfootball-2.10.2.tar.gz
sed -i 's/make -j \$PARALLELISM/make -j 2/' gfootball-2.10.2/gfootball/build_game_engine.sh
sed -i 's/make -j nproc/make -j 2/' gfootball-2.10.2/third_party/gfootball_engine/__init__.py
grep -n "make -j" gfootball-2.10.2/gfootball/build_game_engine.sh gfootball-2.10.2/third_party/gfootball_engine/__init__.py
cd /root/gf/gfootball-2.10.2 && python3 -m pip install --no-build-isolation --no-cache-dir .

echo "=== [5/5] verifikasi ==="
cd /root/hmarl-grf && python3 -c "import numpy, torch, gym, gfootball; print('numpy', numpy.__version__, 'torch', torch.__version__, 'gym', gym.__version__)"
cd /root/hmarl-grf && PYTHONPATH=/root/hmarl-grf timeout 300 python3 -c "
from hmarl.env import create_raw_env
env = create_raw_env(env_name='11_vs_11_easy_stochastic', num_agents=11, rewards='scoring,checkpoints')
o = env.reset(); print('reset ok', type(o))
"
echo "=== INSTALL DONE rc=$? ==="
