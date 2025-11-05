# Quick Start Guide

## Activating the Virtual Environment

### Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

If you get an execution policy error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Alternative (Command Prompt):
```cmd
venv\Scripts\activate
```

You'll know it's activated when you see `(venv)` at the beginning of your command prompt.

## Running the Script

Once the virtual environment is activated, run:

### Basic usage (default: 2 ZH/s threshold, first-touch mode):
```bash
python main.py
```

### Custom threshold and mode:
```bash
python main.py --threshold 2.0 --mode first_touch
```

### Sustained break mode (14 consecutive days):
```bash
python main.py --threshold 2.0 --mode sustained_break --days 14
```

### Extended forecast with ensemble:
```bash
python main.py --threshold 2.0 --forecast-steps 730 --use-ensemble
```

### Select specific models only:
```bash
python main.py --threshold 2.0 --models sarima sarimax
```

### Save the forecast plot:
```bash
python main.py --threshold 2.0 --save-plot forecast.png
```

## All Available Options:
```bash
python main.py --help
```

## Deactivating the Virtual Environment

When you're done, deactivate with:
```bash
deactivate
```

