import os
import sys
import torch
import numpy as np
from torch import nn
from datetime import datetime
import random
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import wandb
import math
from glob import glob

# Add Pix2Seq-master to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Pix2Seq-master'))

# Import pix2seq components
from model import Encoder, Decoder, EncoderDecoder
from tokenizer import Tokenizer
from dataset import get_loaders, split_df
from config import CFG
from preprocess import build_df
from utils import seed_everything, AvgMeter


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


def compute_detection_metrics(predictions, ground_truth_bboxes, ground_truth_labels, iou_threshold=0.5):
    """Compute detection metrics (precision, recall, F1) for reward calculation.
    
    Args:
        predictions: List of tuples (label, [xmin, ymin, xmax, ymax])
        ground_truth_bboxes: List of ground truth bboxes [xmin, ymin, xmax, ymax]
        ground_truth_labels: List of ground truth labels
        iou_threshold: IoU threshold for considering a detection as correct
    
    Returns:
        Tuple of (precision, recall, f1_score)
    """
    if len(predictions) == 0:
        return 0.0, 0.0, 0.0 if len(ground_truth_labels) > 0 else 1.0
    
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
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1_score


class Pix2SeqGRPOTrainer:
    """Custom GRPO trainer for Pix2Seq model."""
    
    def __init__(self, model, tokenizer, train_loader, valid_loader, 
                 reward_funcs, args):
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.reward_funcs = reward_funcs
        self.args = args
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        
        # Initialize scheduler
        num_training_steps = args.num_train_epochs * len(train_loader)
        num_warmup_steps = int(args.warmup_ratio * num_training_steps)
        self.lr_scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_training_steps=num_training_steps,
            num_warmup_steps=num_warmup_steps
        )
        
    
    def generate_sequences(self, images, max_length=None):
        """
        Vectorized generation for the entire batch.
        """
        self.model.eval()
        batch_size = images.size(0)
        
        # Start with BOS token for the whole batch
        # shape: [batch_size, 1]
        tgt = torch.full((batch_size, 1), self.tokenizer.BOS_code, dtype=torch.long, device=images.device)
        
        with torch.no_grad():
            for _ in range(max_length or self.tokenizer.max_len - 1):
                # pred shape: [batch_size, vocab_size] - decoder.predict already returns only the last token's logits
                pred = self.model.predict(images, tgt)
                
                # pred is already the logits for the next token [batch_size, vocab_size]
                next_token_logits = pred
                
                # 强制使用采样 (Sampling) 以支持 GRPO
                # 使用 Temperature
                temperature = getattr(self.args, 'temperature', 1.0)
                next_token_logits = next_token_logits / temperature
                probs = torch.softmax(next_token_logits, dim=-1)
                
                # 进行采样 - 确保始终使用采样而非贪婪解码
                next_token = torch.multinomial(probs, 1)
                
                tgt = torch.cat([tgt, next_token], dim=1)
                
                # 简单的停止条件：如果所有序列都包含 EOS，可以提前停止（为了性能可暂略）
                
        return tgt # 返回 [batch_size, seq_len]
    
    def compute_rewards(self, generated_sequences, ground_truth_data):
        """Compute rewards for generated sequences.
        
        Args:
            generated_sequences: [batch_size, seq_len] tensor
            ground_truth_data: list of dicts with 'labels' and 'bboxes'
        """
        rewards = []
        batch_size = generated_sequences.size(0)
        
        for i in range(batch_size):
            gen_seq = generated_sequences[i]
            # Decode the generated sequence to get predictions
            try:
                # Filter out PAD tokens before decoding
                valid_tokens = gen_seq[gen_seq != self.tokenizer.PAD_code]
                pred_labels, pred_bboxes = self.tokenizer.decode(valid_tokens)
                
                # Get ground truth for this sample
                gt_item = ground_truth_data[i]
                gt_labels = gt_item['labels']
                gt_bboxes = gt_item['bboxes']
                
                # Calculate detection metrics
                precision, recall, f1_score = compute_detection_metrics(
                    list(zip(pred_labels, pred_bboxes)), 
                    gt_bboxes, 
                    gt_labels,
                    iou_threshold=0.5
                )
                
                # Combine metrics into a single reward
                # Weight F1 more heavily as it balances precision and recall
                reward = f1_score * 80 + precision * 10 + recall * 10
                
                rewards.append(reward)
            except Exception as e:
                # If decoding fails, assign 0 reward
                rewards.append(0.0)
        
        return rewards
    
    def train_step(self, images, targets):
        """
        Correct GRPO implementation with vectorized operations.
        """
        self.model.train()
        
        # 1. 准备参数
        batch_size = images.size(0)
        num_generations = getattr(self.args, 'num_generations', 4)
        
        # 2. 扩展输入以进行并行生成 (或多次循环，这里为了显存安全选择循环收集)
        # 结构：all_gen_sequences[generation_idx] -> batch_sequences
        all_gen_sequences = []
        all_rewards = [] # shape 将整理为 [batch_size, num_generations]
        
        # --- 生成阶段 (Sampling) ---
        for _ in range(num_generations):
            # 生成一个 batch 的序列
            seqs = self.generate_sequences(images)
            all_gen_sequences.append(seqs)
            
            # 计算当前生成的奖励
            # 解析 ground truth (这就沿用你原来的逻辑，提取targets里的真值)
            ground_truth_data = self._extract_ground_truth(targets) 
            rewards = self.compute_rewards(seqs, ground_truth_data) 
            # 返回 list of floats
            all_rewards.append(rewards)
            
        # 3. 整理奖励并计算 Advantage (Group Relative)
        # 变换为 Tensor: [num_generations, batch_size] -> 转置为 [batch_size, num_generations]
        rewards_tensor = torch.tensor(all_rewards, device=images.device, dtype=torch.float32).t() 
        
        # === GRPO 核心逻辑 ===
        # 在 dim=1 (generations) 维度上计算均值和标准差
        mean_rewards = rewards_tensor.mean(dim=1, keepdim=True)
        std_rewards = rewards_tensor.std(dim=1, keepdim=True)
        
        # 避免除以 0 (当所有生成结果奖励一样时)
        std_rewards = torch.clamp(std_rewards, min=1e-8)
        
        # 计算 Advantage
        advantages = (rewards_tensor - mean_rewards) / std_rewards
        # ===================

        # 4. 计算 Policy Gradient Loss
        # 我们需要计算生成序列的 log_prob。
        # 为了高效，我们可以将所有生成的序列拼在一起处理，或者分批处理。
        # 这里为了逻辑清晰，我们将 flat 之后的 inputs 一次性送入模型（注意显存）。
        
        # Flatten 数据: [batch_size * num_generations, seq_len]
        flat_images = images.repeat_interleave(num_generations, dim=0)
        flat_seqs = torch.cat(all_gen_sequences, dim=0)  # [B*G, Seq_Len]
        flat_advantages = advantages.reshape(-1) # [batch_size * num_generations]

        # 准备 inputs 和 targets
        pg_inputs = flat_seqs[:, :-1] # 输入
        pg_targets = flat_seqs[:, 1:] # 预测目标
        
        # 前向传播 (带梯度)
        # 注意：这里需要 model 支持 batch_size * num_generations 的大小
        # 如果显存不够，需要再切分 chunk
        preds = self.model(flat_images, pg_inputs) # [B*G, Seq_Len, Vocab]
        log_probs = torch.log_softmax(preds, dim=-1)
        
        # Gather log probs of the generated tokens
        # pg_targets: [B*G, Seq_Len] -> unsqueeze -> [B*G, Seq_Len, 1]
        selected_log_probs = log_probs.gather(2, pg_targets.unsqueeze(-1)).squeeze(-1)
        
        # Mask padding (假设 tokenizer.PAD_code 是 pad_idx)
        mask = (pg_targets != self.tokenizer.PAD_code).float()
        
        # Sum log probs over the sequence length
        sequence_log_probs = (selected_log_probs * mask).sum(dim=1)
        
        # GRPO Loss = - mean( Advantage * LogProb )
        pg_loss = - (flat_advantages.detach() * sequence_log_probs).mean()
        
        # 5. Supervised Loss (Original Data)
        # 这部分保持你原来的逻辑，确保模型不崩
        sl_inputs = targets[:, :-1]
        sl_targets = targets[:, 1:]
        sl_preds = self.model(images, sl_inputs)
        sl_loss = torch.nn.functional.cross_entropy(sl_preds.reshape(-1, sl_preds.size(-1)), 
                                  sl_targets.reshape(-1), 
                                  ignore_index=self.tokenizer.PAD_code)
        
        # 6. Backward
        supervised_loss_weight = getattr(self.args, 'supervised_loss_weight', 0.5)
        total_loss = pg_loss + supervised_loss_weight * sl_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        if hasattr(self.args, 'max_grad_norm') and self.args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
        self.optimizer.step()
        if hasattr(self.lr_scheduler, 'step'):
            self.lr_scheduler.step()
        
        return total_loss.item(), pg_loss.item(), sl_loss.item(), rewards_tensor.mean().item()

    def _extract_ground_truth(self, targets):
        """Helper to extract GT from targets batch"""
        ground_truth_data = []
        for target in targets:
            try:
                # 过滤 PAD
                valid_tokens = target[target != self.tokenizer.PAD_code]
                gt_labels, gt_bboxes = self.tokenizer.decode(valid_tokens)
                ground_truth_data.append({
                    'labels': gt_labels, 
                    'bboxes': gt_bboxes
                })
            except:
                ground_truth_data.append({
                    'labels': np.array([]), 
                    'bboxes': np.array([])
                })
        return ground_truth_data
    
    def train(self):
        """Main training loop."""
        best_reward = float('-inf')
        
        # 使用config中的epochs参数
        num_epochs = getattr(self.args, 'epochs', 25)
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}")
            

            
            epoch_loss = AvgMeter()
            epoch_pg_loss = AvgMeter()
            epoch_sl_loss = AvgMeter()
            epoch_reward = AvgMeter()
            
            for batch_idx, (images, targets) in enumerate(tqdm(self.train_loader, 
                                                              desc=f"Training Epoch {epoch+1}")):
                images = images.to(CFG.device, non_blocking=True)
                targets = targets.to(CFG.device, non_blocking=True)
                
                loss, pg_loss, sl_loss, reward = self.train_step(images, targets)
                
                epoch_loss.update(loss, images.size(0))
                epoch_pg_loss.update(pg_loss, images.size(0))
                epoch_sl_loss.update(sl_loss, images.size(0))
                epoch_reward.update(reward, images.size(0))
                
                # Log batch metrics
                logging_steps = getattr(self.args, 'logging_steps', 10)
                if batch_idx % logging_steps == 0:
                   pass
            
            print(f"Train Loss: {epoch_loss.avg:.4f}, "
                  f"PG Loss: {epoch_pg_loss.avg:.4f}, "
                  f"SL Loss: {epoch_sl_loss.avg:.4f}, "
                  f"Avg Reward: {epoch_reward.avg:.4f}")
            
            # Log epoch metrics
            """  if report_to == "wandb":
                    wandb.log({
                        "train_epoch_loss": epoch_loss.avg,
                        "train_epoch_pg_loss": epoch_pg_loss.avg,
                        "train_epoch_sl_loss": epoch_sl_loss.avg,
                        "train_epoch_reward": epoch_reward.avg,
                        "epoch": epoch + 1
                    })
                """
            # Save best model based on reward
            if epoch_reward.avg > best_reward:
                best_reward = epoch_reward.avg
                output_dir = getattr(self.args, 'output_dir', './outputs')
                os.makedirs(output_dir, exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'reward': best_reward,
                }, os.path.join(output_dir, 'pix2seq_grpo_best_model.pth'))
                print(f"Saved Best Model with reward: {best_reward:.4f}")
        
        print(f"Training completed. Best reward achieved: {best_reward:.4f}")



class Pix2SeqGRPOConfig:
    """Configuration for Pix2Seq GRPO training."""
    
    def __init__(self,
                 learning_rate=8e-6,
                 weight_decay=0.1,
                 warmup_ratio=0.01,
                 logging_steps=10,
                 num_generations=4,
                 max_grad_norm=0.1,
                 report_to="wandb",
                 output_dir="pix2seq_outputs",
                 num_train_epochs=3,
                 generation_strategy="sampling",  # Force sampling for GRPO
                 temperature=1.0,
                 supervised_loss_weight=0.5):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.logging_steps = logging_steps
        self.num_generations = num_generations
        self.max_grad_norm = max_grad_norm
        self.report_to = report_to
        self.output_dir = output_dir
        self.num_train_epochs = num_train_epochs
        self.generation_strategy = generation_strategy  # Now defaults to "sampling" for GRPO
        self.temperature = temperature
        self.supervised_loss_weight = supervised_loss_weight


def main():
    # Set random seed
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

    train_df, valid_df = split_df(df)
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

    # Define reward functions (though they're integrated in the trainer)
    reward_funcs = []  # Will be handled within the trainer

    # Configure training
    training_args = Pix2SeqGRPOConfig(
        learning_rate=8e-6,
        weight_decay=0.1,
        warmup_ratio=0.01,
        logging_steps=5,
        num_generations=3,  # Number of generations per image for policy gradient
        max_grad_norm=0.1,
        report_to="wandb",
        output_dir="pix2seq_outputs",
        num_train_epochs=3,
        generation_strategy="sampling",  # Use sampling for GRPO
        temperature=1.0,
        supervised_loss_weight=0.5  # Weight of supervised loss vs policy gradient
    )
    
    # Create trainer
    trainer = Pix2SeqGRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        reward_funcs=reward_funcs,
        args=training_args
    )
    
    # Create output directory
    os.makedirs(training_args.output_dir, exist_ok=True)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()