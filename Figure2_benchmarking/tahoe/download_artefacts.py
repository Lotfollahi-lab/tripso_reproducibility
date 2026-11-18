import wandb
import os

ENTITY   = "mll_sut"      
PROJECT  = "scGPL"      
ARTIFACT = "model-2026-06-17_gp_transformer_tahoe_Global_9bd" 
VERSION  = "latest" 
# --------------------------------------------

DOWNLOAD_DIR = "./TAHOE_global_model"

def main():
    # Authenticate — will use WANDB_API_KEY env var if set,
    # otherwise prompts interactively
    wandb.login()

    api = wandb.Api()

    artifact_path = f"{ENTITY}/{PROJECT}/{ARTIFACT}:{VERSION}"
    print(f"Fetching artifact: {artifact_path}")

    artifact = api.artifact(artifact_path)

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    artifact.download(root=DOWNLOAD_DIR)

    print(f"\nDownload complete! Files saved to: {DOWNLOAD_DIR}")
    for f in artifact.files():
        print(f"  - {f.name}")

if __name__ == "__main__":
    main()