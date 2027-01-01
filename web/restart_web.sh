#!/bin/bash
cd /Users/kid/AlphaZero_Gomoku_15x15_v24/web
nohup ../.venv/bin/python -u app.py > web_restart_last.log 2>&1 < /dev/null &
sleep 8
pgrep -fl app.py | cut -c1-60
