
from huggingface_hub import HfApi
from google.colab import userdata
import os

HF_TOKEN = userdata.get("HF_TOKEN")   # read from environment
api = HfApi(token=HF_TOKEN)

api.upload_folder(
    folder_path="tourism_project/deployment",  # the local folder containing your files
    # replace with your repoid
    repo_id="Raj2809/Tourism-Package-Prediction",  # the target repo
    repo_type="space",  # dataset, model, or space
    path_in_repo=""  # optional: subfolder path inside the repo
)
