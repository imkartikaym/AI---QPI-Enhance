# QPI-Enhance
Fedora, Python 3.12, CPU:

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    python -m src.enhance        # train (synthetic only)
    python -m src.experiments    # held-out synthetic comparison
    python -m pytest
    streamlit run dashboard/app.py

LLM (optional): `set -a; source .env; set +a` after copying .env.example. It sends computed numbers to the API.

Real data: data/raw/NAME/ with one 2-D TIFF/PNG per plane and z.csv (filename,z_um; 0 = focus).
Enter measured wavelength and pixel size in the dashboard.

Limits: synthetic pure-phase objects only; periodic boundaries; TV is applied after TIE (not a joint
TIE+TV solve); the baseline repository's solver is not integrated; observations use global statistics only.
Registration is off by default: phase correlation between defocused planes increased synthetic error.
