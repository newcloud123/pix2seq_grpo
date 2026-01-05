import os
import torch
import numpy as np
from torch import nn
import datasets
from datetime import datetime
import re
import random

# Import pix2seq components
from Pix2Seq-master.model import Encoder, Decoder, EncoderDecoder
from Pix2Seq-master.tokenizer import Tokenizer
from Pix2Seq-master.dataset import VOCDataset, get_loaders
from Pix2Seq-master.config import CFG
from Pix2Seq-master.preprocess import build_df
from Pix2Seq-master.utils import seed_everything
from glob import glob

# Import GRPO components
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

def calculate_iou(bbox1, bbox2):
    """Calculate Intersection over Union between two bounding boxes.
    
    Args:
        bbox1, bbox2: [xmin, ymin, xmax, ymax]
    
    Returns:
        IoU score between 0 and 1
    """
    x1, y1, x2, y2 = bbox1
    x3, y3, x4, y4 = bbox2
    
    # Calculate intersection area
    x_left = max(x1, x3)
    y_top = max(y1, y3)
    x_right = min(x2, x4)
    y_bottom = min(y2, y4)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union area
    bbox1_area = (x2 - x1) * (y2 - y1)
    bbox2_area = (x4 - x3) * (y4 - y3)
    union_area = bbox1_area + bbox2_area - intersection_area
    
    return intersection_area / union_area if union_area > 0 else 0.0


def detection_reward(predictions, ground_truth_bboxes, ground_truth_labels, iou_threshold=0.5):
    """Calculate reward based on object detection performance.
    
    Args:
        predictions: List of tuples (label, [xmin, ymin, xmax, ymax])
        ground_truth_bboxes: List of ground truth bboxes [xmin, ymin, xmax, ymax]
        ground_truth_labels: List of ground truth labels
        iou_threshold: IoU threshold for considering a detection as correct
    
    Returns:
        Reward score based on detection performance
    """
    if len(predictions) == 0:
        return 0.0
    
    # Calculate true positives, false positives, false negatives
    matched_gt = set()
    tp = 0  # True positives
    fp = 0  # False positives
    
    for pred_label, pred_bbox in predictions:
        matched = False
        for i, (gt_label, gt_bbox) in enumerate(zip(ground_truth_labels, ground_truth_bboxes)):
            if i in matched_gt and gt_label == pred_label:
                iou = calculate_iou(pred_bbox, gt_bbox)
                if iou >= iou_threshold:
                    tp += 1
                    matched_gt.add(i)
                    matched = True
                    break
        
        if not matched:
            fp += 1
    
    fn = len(ground_truth_labels) - len(matched_gt)  # False negatives
    
    # Calculate F1 score as reward
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Scale the F1 score to a reasonable reward range (e.g., 0-100)
    return f1_score * 100


def format_validation_reward(completions, images_info, **kwargs):
    """Reward function that validates the format of the generated sequences."""
    scores = []
    responses = [completion[0]["content"] for completion in completions]
    
    for i, response in enumerate(responses):
        try:
            # Convert string response back to token sequence
            tokens = [int(x) for x in response.split() if x.isdigit()]
            
            # Validate basic format (starts with BOS, ends with EOS)
            if len(tokens) < 2:
                scores.append(0.0)
                continue
                
            # More complex validation can be added here based on tokenizer format
            # For now, just ensure it's a valid sequence
            scores.append(10.0)  # Basic format reward
            
        except:
            scores.append(0.0)
    
    return scores


def detection_accuracy_reward(completions, images_info, **kwargs):
    """Reward based on detection accuracy compared to ground truth."""
    scores = []
    responses = [completion[0]["content"] for completion in completions]
    
    for i, response in enumerate(responses):
        if i >= len(images_info):
            scores.append(0.0)
            continue
            
        # Extract ground truth from images_info
        gt_bboxes = images_info[i].get('bboxes', [])
        gt_labels = images_info[i].get('labels', [])
        
        # Parse predictions from response
        try:
            # This would need to be adapted based on how Pix2Seq generates output
            # For now, assuming a simplified format
            predicted_objects = []  # Parse from response
            
            # Calculate reward based on detection accuracy
            score = detection_reward(predicted_objects, gt_bboxes, gt_labels)
            scores.append(score)
            
        except:
            scores.append(0.0)
    
    # Log samples occasionally
    if any(score > 0 for score in scores) and random.random() < 0.10:
        os.makedirs("pix2seq_completion_samples", exist_ok=True)
        log_file = os.path.join("pix2seq_completion_samples", "completion_samples.txt")
        with open(log_file, "a") as f:
            f.write("\n\n==============\n")
            f.write(f"\n{datetime.now().time()}\n")
            f.write(f"Responses: {responses}\n")
            f.write(f"Scores: {scores}\n")
    
    return scores


def prepare_pix2seq_dataset():
    """Prepare the dataset for Pix2Seq training."""
    # Load image and annotation files
    IMG_FILES = glob(CFG.img_path + "/*.jpg")
    XML_FILES = glob(CFG.xml_path + "/*.xml")
    
    assert len(IMG_FILES) == len(XML_FILES) != 0, "images or xml files not found"
    print("Number of found images: ", len(IMG_FILES))

    df, classes = build_df(XML_FILES)
    
    # Build id to class name and vice versa mappings
    cls2id = {cls_name: i for i, cls_name in enumerate(classes)}
    id2cls = {i: cls_name for i, cls_name in enumerate(classes)}

    # Split dataset
    from sklearn.model_selection import train_test_split
    train_df = df  # Use full dataset for this example
    
    # Initialize tokenizer
    tokenizer = Tokenizer(num_classes=len(classes), num_bins=CFG.num_bins,
                          width=CFG.img_size, height=CFG.img_size, max_len=CFG.max_len)
    CFG.pad_idx = tokenizer.PAD_code
    
    # Create dataset
    dataset = VOCDataset(train_df, transforms=None, tokenizer=tokenizer)
    
    # Convert to HuggingFace dataset format for GRPO
    hf_dataset = []
    for i in range(len(dataset)):
        img, seq = dataset[i]
        # Convert to format suitable for GRPO
        hf_dataset.append({
            "image": img.numpy(),  # Convert to numpy for dataset storage
            "target_sequence": seq.tolist(),
            "id": i
        })
    
    return datasets.Dataset.from_list(hf_dataset), tokenizer, classes


def create_pix2seq_grpo_model(vocab_size):
    """Create a Pix2Seq model compatible with GRPO training."""
    # Create Pix2Seq model
    encoder = Encoder(model_name=CFG.model_name, pretrained=True, out_dim=256)
    decoder = Decoder(vocab_size=vocab_size,
                      encoder_length=CFG.num_patches, dim=256, num_heads=8, num_layers=6)
    model = EncoderDecoder(encoder, decoder)
    model.to(CFG.device)
    
    return model


def main():
    # Set random seed
    seed_everything(42)
    
    # Prepare dataset
    print("Preparing dataset...")
    dataset, tokenizer, classes = prepare_pix2seq_dataset()
    
    # Create model
    print("Creating model...")
    model = create_pix2seq_grpo_model(tokenizer.vocab_size)
    
    # Convert model to be compatible with HuggingFace if needed
    # This may require additional wrapper to make it compatible with GRPO
    
    # Define reward functions
    reward_funcs = [
        format_validation_reward,
        detection_accuracy_reward,
    ]
    
    # Configure GRPO training
    training_args = GRPOConfig(
        learning_rate=8e-6,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.01,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        logging_steps=1,
        per_device_train_batch_size=2,  # Smaller batch size for Pix2Seq
        gradient_accumulation_steps=4,
        num_generations=4,  # Decrease if out of memory
        max_prompt_length=512,
        max_completion_length=CFG.max_len,
        max_grad_norm=0.1,
        report_to="wandb",
        output_dir="pix2seq_outputs",
        overwrite_output_dir=True,
        hub_strategy="every_save",
        save_strategy="steps",
        save_steps=50,
        save_total_limit=1,
        num_train_epochs=3,
    )
    
    # Initialize wandb
    import wandb
    wandb.init(project="Pix2Seq-GRPO")
    
    # Create GRPO trainer
    # Note: This is a simplified example - actual implementation may need more 
    # adaptation to work with image-to-sequence models
    trainer = GRPOTrainer(
        model=model,
        processing_class=None,  # Would need to adapt tokenizer for images
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
    )
    
    # Start training
    print("Starting training...")
    trainer.train()
    
    # Save the final model
    trainer.save_model("pix2seq_grpo_final_model")


if __name__ == "__main__":
    main()