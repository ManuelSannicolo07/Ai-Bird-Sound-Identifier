import os
import config

print("=" * 50)
print("CHECK ENVIRONMENT")
print("=" * 50)

paths = {
    "Model": os.path.join(config.PATH_MODELS, "best_model.pth"),
    "Training CSV": config.PATH_TRAIN_SEGMENTS,
    "Validation CSV": config.PATH_VAL_SEGMENTS,
    "Audio folder": config.PATH_TRAIN_AUDIO,
}

for name, path in paths.items():
    print(f"\n{name}:")
    print("Path:", path)
    print("Exists:", os.path.exists(path))
    

print("DATASET:", config.PATH_DATASET)
print("TRAIN CSV:", os.path.exists(config.PATH_TRAIN_CSV))
print("TRAIN AUDIO:", os.path.exists(config.PATH_TRAIN_AUDIO))
print("VALIDATION METADATA:", os.path.exists(config.PATH_VAL_SEGMENTS))
print("BEST MODEL:", os.path.exists(
    os.path.join(config.PATH_MODELS, "best_model.pth")
))

os.path.exists(config.PATH_VAL_SEGMENTS)