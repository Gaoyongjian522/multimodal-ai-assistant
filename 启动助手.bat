@echo off
chcp 65001 >nul
title 多模态AI助手
cd /d "%~dp0"
python menu.py
if errorlevel 1 pause
