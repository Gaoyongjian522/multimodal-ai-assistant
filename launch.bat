@echo off
chcp 65001 >nul
title Multimodal AI Assistant
cd /d "%~dp0"
python menu.py
if errorlevel 1 pause
