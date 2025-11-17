---
title: MoodSpace
emoji: 🚀
colorFrom: purple
colorTo: yellow
sdk: gradio
sdk_version: 5.24.0
app_file: app.py
pinned: false
---

This repository is for the local deployment of the [HuggingFace Demo](https://huggingface.co/spaces/huzey/MoodSpace)

step1: pip install -r ./requirements.txt

step2: run `python app.py` or `_demo__interpolate.ipynb`

carol way to run: python -m pip install --upgrade --no-cache-dir -r requirements.txt
MPLCONFIGDIR=$(pwd)/.matplotlib_cache python app.py

