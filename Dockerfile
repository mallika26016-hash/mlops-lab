FROM python:3.14-slim
WORKDIR /app

# Install the libraries first: Docker re-uses this layer until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Add the code, the trained model and the scaler
COPY src/ src/
COPY models/model.joblib models/model.joblib
COPY data/processed/scaler.joblib data/processed/scaler.joblib

EXPOSE 5000
CMD ["gunicorn", "-b", "0.0.0.0:5000", "-w", "2", "src.app:app"]