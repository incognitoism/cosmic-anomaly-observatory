from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import io

class TabularAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))
    
app = FastAPI(title="Neutrino/Anomaly Detection from excessive background radiation API")

#CORS HANDSHAKE 

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],  
)

device = torch.device('cpu')
input_dim = 5

model_path = "trained_model/tabular_autoencoder_best.pth"
model = TabularAutoencoder(input_dim=input_dim).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

stats_path = "trained_model/normalization_stats.pt"
stats = torch.load(stats_path)
data_mean = stats['mean']
data_std = stats['std']

print("Backend Model loaded Successfully")

@app.post("/analyze/")
async def analyze_events(file: UploadFile = File(...)):
    """
    Accepts a .txt file, runs anomaly detection, and returns the results.
    """
    try:
     
        contents = await file.read()
        buffer = io.StringIO(contents.decode("utf-8"))
        
        
        column_names = ["MJD", "RA_deg", "Dec_deg", "Unc_deg", "log10_Ereco"]
        df = pd.read_csv(buffer, delim_whitespace=True, comment='#', header=None, names=column_names)

       
        for col in column_names:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df.dropna(inplace=True)

        if df.empty:
            raise HTTPException(status_code=400, detail="No valid data found in the uploaded file.")

        
        data_tensor = torch.tensor(df.values, dtype=torch.float32)
        normalized_data = (data_tensor - data_mean) / data_std

       
        with torch.no_grad():
            reconstructed = model(normalized_data.to(device))
            loss = torch.mean((normalized_data.to(device) - reconstructed)**2, axis=1)
            anomaly_scores = loss.cpu().numpy()

       
        df['anomaly_score'] = anomaly_scores
        results_df = df.sort_values(by='anomaly_score', ascending=False)
        
        return results_df.to_dict(orient="records")

    except Exception as e:
        
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "Welcome to the Cosmic Anomaly Detection API"}