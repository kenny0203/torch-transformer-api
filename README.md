py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

# Install CPU version of PyTorch explicitly
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install the remaining dependencies
python -m pip install -r requirements.txt

# Train model (creates artifacts/model.pt)
python train.py

# Run API
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
