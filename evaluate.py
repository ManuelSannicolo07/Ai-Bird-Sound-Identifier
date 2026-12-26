import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import config
from model import BirdSoundCNN
from dataset import BirdSoundDataset


def main():
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"using: {device}", "\n"*2)
    
    
    # model
    
    model_path = os.path.join(config.PATH_MODELS, "best_model.pth")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"File not found: {model_path}")
    
    checkpoint = torch.load(
        model_path,
        map_location= device,
        weights_only= False
    )
    
    class_to_idx = checkpoint["class_to_idx"]
    
    idx_to_class = {
        index: label
        for label, index in class_to_idx.items()
    }
    
    num_classes = len(class_to_idx)
    print(f"Number of classes: {num_classes}")
    print(f"Model epoch: {checkpoint.get('epoch', 'Unknown')}")
    
    
    model = BirdSoundCNN(num_classes=num_classes)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    print("Loading of model compelted", "\n"*2)
    
    # validation 
    
    val_dataset = BirdSoundDataset(
        csv_path= config.PATH_VAL_SEGMENTS,
        class_to_idx=class_to_idx,
        max_segments_per_recording=None
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )
    
    
    
    # predictions
    
    all_predictions = []
    all_labels = []
    
    print("starting evaluation...\n")
    
    
    with torch.no_grad():
        
        for batch_idx, (mel_specs, labels) in enumerate(val_loader):
            mel_specs = mel_specs.to(device)
            labels = labels.to(device)
            
            outputs = model(mel_specs)
            
            predictions = torch.argmax(outputs, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if (batch_idx + 1) % 100 == 0:
                print(f"Processed {batch_idx+1}/{len(val_loader)} batches")
            
            
        
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    
    
    # calculate metrix
    
    accuracy = accuracy_score(all_labels, all_predictions)
    
    precision = precision_score(
        all_labels,
        all_predictions,
        average = "macro",
        zero_division=0
    )
    
    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )
        
        
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )
    
    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )
    
    
    print("\n========== EVALUATION RESULTS ==========")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("========================================")
    
    
    
    
    # classification report
    
    labels_ordered = list(range(num_classes))
    
    target_names = [idx_to_class[label] for label in labels_ordered]
    
    report = classification_report(
        all_labels,
        all_predictions,
        labels = labels_ordered,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )
    
    report_df = pd.DataFrame(report).transpose()

    os.makedirs(config.PATH_RESULTS, exist_ok=True)
    
    
    report_path = os.path.join(
        config.PATH_RESULTS,
        "classification_report.csv"
    )

    report_df.to_csv(report_path)
    
    
    # save metrics
    
    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(macro_f1),
        "f1_weighted": float(weighted_f1),
        "num_classes": num_classes,
        "validation_samples": len(all_labels)
    }

    metrics_path = os.path.join(
        config.PATH_RESULTS,
        "evaluation_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)
        
    
    
    # confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels = labels_ordered
    )
    
    cm_path = os.path.join(
        config.PATH_RESULTS,
        "confusion_matrix.csv"
    )
    
    cm_df = pd.DataFrame(
        cm,
        index = target_names,
        columns= target_names,
    )
    
    cm_df.to_csv(cm_path)
    
    plt.figure(figsize=(18, 16))

    plt.imshow(cm, interpolation="nearest", aspect="auto")
    plt.title("Bird Species Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.colorbar()

    plt.tight_layout()

    plot_path = os.path.join(
        config.PATH_PLOTS,
        "confusion_matrix.png"
    )

    os.makedirs(config.PATH_PLOTS, exist_ok=True)

    plt.savefig(plot_path, dpi=200)
    plt.close()
    
    print("\nEvaluation completed!")
    print(f"Metrics: {metrics_path}")
    print(f"Classification report: {report_path}")
    print(f"Confusion matrix: {cm_path}")
    print(f"Confusion matrix plot: {plot_path}")


if __name__ == "__main__":
    main()