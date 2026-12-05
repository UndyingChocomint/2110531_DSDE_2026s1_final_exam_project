from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "source"
MODEL_DIR = PROJECT_ROOT / "models"


#------------------------------
# model.py Settings
#------------------------------

# 1. Settings 

# 1.1 Dataset Path
TRAIN_PATH = DATA_DIR / "processed" / "train.pt"
VAL_PATH = DATA_DIR / "processed" / "val.pt"

# 1.2 Training Configuration
BATCH_SIZE = 32
NUM_WORKERS = 4
MAX_EPOCHS = 10
LEARNING_RATE = 1e-5
SEED = 42
IMAGE_SIZE = 224
NEGATIVE_SAMPLE = 0.9
POS_WEIGHT = 0.5

# 1.3 Model Configuration
USE_DETECTOR = True  # Set False for a lighter scene+tabular baseline
FREEZE_SCENE = True  # Fine-tune later only if enough labeled accidents