import os
import torch
import numpy as np
from torch import nn
import datasets
from datetime import datetime
import re
import random
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import wandb

# Import pix2seq components
from Pix2Seq-master.model import Encoder, Decoder, EncoderDecoder
from Pix2Seq-master.tokenizer import Tokenizer
from Pix2Seq-master.dataset import VOCDataset, get_loaders
from Pix2Seq-master.config import CFG
from Pix2Seq-master.preprocess import build_df
from Pix2Seq-master.utils import seed_everything, AvgMeter
from Pix2Seq-master.engine import train_epoch
from glob import glob

# Import GRPO components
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
            if i not in matched_gt and gt_label == pred_label:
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


def format_validation_reward(model, dataloader, tokenizer, device):
    """Reward function that validates the format of the generated sequences."""
    model.eval()
    total_reward = 0.0
    count = 0
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = images.to(device)
            targets = targets.to(device)
            
            # Generate predictions
            batch_size = images.size(0)
            generated_sequences = []
            
            # For each image in the batch, generate sequence
            for i in range(batch_size):
                img = images[i:i+1]  # Shape: [1, C, H, W]
                
                # Start with BOS token
                tgt = torch.LongTensor([[tokenizer.BOS_code]]).to(device)
                
                # Generate sequence step by step
                for _ in range(tokenizer.max_len - 1):
                    with torch.no_grad():
                        pred = model.predict(img, tgt)
                        next_token = torch.argmax(pred, dim=-1)
                        tgt = torch.cat([tgt, next_token.unsqueeze(0)], dim=1)
                        
                        # Stop if EOS token is generated
                        if next_token.item() == tokenizer.EOS_code:
                            break
                
                generated_sequences.append(tgt[0])  # Remove batch dimension
            
            # Calculate reward for each generated sequence
            for i, gen_seq in enumerate(generated_sequences):
                # Decode the generated sequence to get predictions
                try:
                    pred_labels, pred_bboxes = tokenizer.decode(gen_seq)
                    
                    # Extract ground truth for this sample
                    gt_target = targets[i]
                    # We need to extract ground truth labels and bboxes from target
                    # This is a simplified version - in practice, you'd need to reverse the tokenization
                    gt_labels, gt_bboxes = tokenizer.decode(gt_target[gt_target != tokenizer.PAD_code])
                    
                    # Calculate detection reward
                    reward = detection_reward(
                        list(zip(pred_labels, pred_bboxes)), 
                        gt_bboxes, 
                        gt_labels
                    )
                    
                    total_reward += reward
                    count += 1
                except:
                    # If decoding fails, assign 0 reward
                    total_reward += 0.0
                    count += 1
                    
            # Limit number of batches to evaluate to save time
            if batch_idx >= 5:  # Only evaluate first 5 batches
                break
    
    avg_reward = total_reward / count if count > 0 else 0.0
    return avg_reward


def train_pix2seq_with_grpo():
    """Train Pix2Seq model using GRPO (simulated approach)."""
    seed_everything(42)

    # Load data
    IMG_FILES = glob(CFG.img_path + "/*.jpg")
    XML_FILES = glob(CFG.xml_path + "/*.xml")
    assert len(IMG_FILES) == len(
        XML_FILES) != 0, "images or xml files not found"
    print("Number of found images: ", len(IMG_FILES))

    df, classes = build_df(XML_FILES)
    # Build id to class name and vice versa mappings
    cls2id = {cls_name: i for i, cls_name in enumerate(classes)}
    id2cls = {i: cls_name for i, cls_name in enumerate(classes)}

    train_df, valid_df = split_df(df)  # Assuming split_df is imported from dataset
    print("Train size: ", train_df['id'].nunique())
    print("Valid size: ", valid_df['id'].nunique())

    tokenizer = Tokenizer(num_classes=len(classes), num_bins=CFG.num_bins,
                          width=CFG.img_size, height=CFG.img_size, max_len=CFG.max_len)
    CFG.pad_idx = tokenizer.PAD_code
    train_loader, valid_loader = get_loaders(
        train_df, valid_df, tokenizer, CFG.img_size, CFG.batch_size, CFG.max_len, tokenizer.PAD_code)

    # Create model
    encoder = Encoder(model_name=CFG.model_name, pretrained=True, out_dim=256)
    decoder = Decoder(vocab_size=tokenizer.vocab_size,
                      encoder_length=CFG.num_patches, dim=256, num_heads=8, num_layers=6)
    model = EncoderDecoder(encoder, decoder)
    model.to(CFG.device)

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

    num_training_steps = CFG.epochs * (len(train_loader.dataset) // CFG.batch_size)
    num_warmup_steps = int(0.05 * num_training_steps)
    lr_scheduler = get_linear_schedule_with_warmup(optimizer,
                                                   num_training_steps=num_training_steps,
                                                   num_warmup_steps=num_warmup_steps)
    
    # Initialize wandb for tracking
    wandb.init(project="Pix2Seq-GRPO-Simulated")
    
    # Training loop with simulated GRPO approach
    best_reward = float('-inf')
    
    for epoch in range(CFG.epochs):
        print(f"Epoch {epoch + 1}")
        wandb.log({"Epoch": epoch + 1})
        
        # Train for one epoch using standard cross-entropy loss
        # This is the "policy update" phase
        model.train()
        train_loss_meter = AvgMeter()
        
        for batch_idx, (images, targets) in enumerate(tqdm(train_loader, desc=f"Training Epoch {epoch+1}")):
            images, targets = images.to(CFG.device, non_blocking=True), targets.to(CFG.device, non_blocking=True)
            
            # Prepare input and target for training
            tgt_input = targets[:, :-1]
            tgt_expected = targets[:, 1:]
            
            # Forward pass
            preds = model(images, tgt_input)
            criterion = nn.CrossEntropyLoss(ignore_index=CFG.pad_idx)
            loss = criterion(preds.reshape(-1, preds.shape[-1]), tgt_expected.reshape(-1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss_meter.update(loss.item(), images.size(0))
            
            # Log training loss
            if batch_idx % 10 == 0:  # Log every 10 batches
                wandb.log({"train_batch_loss": loss.item(), "step": epoch * len(train_loader) + batch_idx})
        
        print(f"Train loss: {train_loss_meter.avg:.4f}")
        wandb.log({"train_epoch_loss": train_loss_meter.avg, "epoch": epoch + 1})
        
        # Evaluate using reward function (this is the "reward computation" phase)
        # In true GRPO, we would generate multiple completions and compute rewards,
        # but for Pix2Seq we adapt the approach
        reward = format_validation_reward(model, valid_loader, tokenizer, CFG.device)
        print(f"Validation reward: {reward:.4f}")
        wandb.log({"validation_reward": reward, "epoch": epoch + 1})
        
        # Update learning rate
        if lr_scheduler is not None:
            lr_scheduler.step()
        
        # Save best model based on reward
        if reward > best_reward:
            best_reward = reward
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'reward': reward,
            }, 'pix2seq_grpo_best_model.pth')
            print(f"Saved Best Model with reward: {reward:.4f}")
        
        # Log learning rate
        wandb.log({"learning_rate": optimizer.param_groups[0]['lr'], "epoch": epoch + 1})
    
    print(f"Training completed. Best reward achieved: {best_reward:.4f}")
    wandb.finish()


def main():
    train_pix2seq_with_grpo()


if __name__ == "__main__":
    main()