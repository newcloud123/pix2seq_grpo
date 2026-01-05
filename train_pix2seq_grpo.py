import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm
import numpy as np
from transformers import get_linear_schedule_with_warmup
from glob import glob

# 添加Pix2Seq-master到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'Pix2Seq-master'))

# 导入pix2seq的组件
from utils import seed_everything
from preprocess import build_df
from dataset import split_df, get_loaders
from tokenizer import Tokenizer
from model import Encoder, Decoder, EncoderDecoder
from config import CFG

# 导入自定义GRPO训练器
from pix2seq_grpo_trainer import Pix2SeqGRPOTrainer


def compute_iou(bbox1, bbox2):
    """
    计算两个边界框的IoU
    bbox格式: [x_min, y_min, x_max, y_max]
    """
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    
    # 计算交集
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    # 检查是否有交集
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    # 计算交集面积
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # 计算两个框的面积
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    
    # 计算并集面积
    union_area = area1 + area2 - inter_area
    
    # 计算IoU
    iou = inter_area / union_area if union_area > 0 else 0.0
    return iou


def compute_detection_reward(generated_tokens, target_tokens, tokenizer, iou_threshold=0.5):
    """
    为对象检测任务计算奖励
    """
    # 解码生成的和目标token序列
    try:
        generated_labels, generated_bboxes = tokenizer.decode(generated_tokens)
        target_labels, target_bboxes = tokenizer.decode(target_tokens)
    except Exception as e:
        # 如果解码失败，返回低奖励
        return 0.0
    
    if generated_labels.shape[0] == 0 or target_labels.shape[0] == 0:
        return 0.0
    
    # 计算IoU-based奖励
    total_iou = 0.0
    matched_targets = set()
    matched_preds = set()
    
    for i in range(len(generated_labels)):
        best_iou = 0.0
        best_target_idx = -1
        
        for j in range(len(target_labels)):
            if j in matched_targets:
                continue  # 跳过已匹配的目标框
            
            # 检查类别是否匹配
            if generated_labels[i] != target_labels[j]:
                continue
            
            iou = compute_iou(generated_bboxes[i], target_bboxes[j])
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_target_idx = j
        
        if best_target_idx != -1:
            total_iou += best_iou
            matched_targets.add(best_target_idx)
            matched_preds.add(i)
    
    # 计算精确率、召回率和F1分数
    precision = len(matched_preds) / len(generated_labels) if len(generated_labels) > 0 else 0
    recall = len(matched_targets) / len(target_labels) if len(target_labels) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # 综合奖励：IoU奖励 + F1分数奖励
    iou_reward = total_iou / max(len(target_labels), 1)
    reward = 0.6 * iou_reward + 0.4 * f1_score
    
    return reward


def format_validation_reward(model, valid_loader, tokenizer, device):
    """
    计算验证集上的平均奖励
    """
    model.eval()
    total_reward = 0
    num_samples = 0
    
    with torch.no_grad():
        for images, targets in valid_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            batch_size = images.size(0)
            generated_sequences = []
            
            for i in range(batch_size):
                # 为每张图像生成序列
                img = images[i:i+1]  # 保持批次维度
                encoder_out = model.encoder(img)
                
                # 自回归生成
                start_token = torch.tensor([tokenizer.BOS_code], device=device).unsqueeze(0)
                tgt = start_token
                
                for _ in range(CFG.max_len - 1):  # 减去开始token的长度
                    output = model.decoder.predict(encoder_out, tgt)
                    next_token = torch.argmax(output[:, -1, :], dim=-1, keepdim=True)
                    tgt = torch.cat([tgt, next_token], dim=1)
                    
                    # 如果生成结束token，则停止
                    if next_token.item() == tokenizer.EOS_code:
                        break
                
                generated_sequences.append(tgt.squeeze(0).cpu())
            
            # 计算奖励
            for gen_seq, target_seq in zip(generated_sequences, targets):
                # 过滤掉填充token
                target_seq = target_seq[target_seq != tokenizer.PAD_code]
                reward = compute_detection_reward(gen_seq, target_seq, tokenizer)
                total_reward += reward
                num_samples += 1
    
    avg_reward = total_reward / num_samples if num_samples > 0 else 0
    return avg_reward


def train_pix2seq_with_grpo():
    """
    使用GRPO方法训练Pix2Seq模型
    """
    print("开始训练Pix2Seq模型...")
    
    # 设置随机种子
    seed_everything(42)
    

    
    # 加载数据文件
    IMG_FILES = glob(CFG.img_path + "/*.jpg")
    XML_FILES = glob(CFG.xml_path + "/*.xml")
    assert len(IMG_FILES) == len(XML_FILES) != 0, "images or xml files not found"
    print("Number of found images: ", len(IMG_FILES))
    
    # 构建数据框和类别映射
    df, classes = build_df(XML_FILES)
    cls2id = {cls_name: i for i, cls_name in enumerate(classes)}
    id2cls = {i: cls_name for i, cls_name in enumerate(classes)}
    
    # 分割训练和验证集
    train_df, valid_df = split_df(df)
    print("Train size: ", train_df['id'].nunique())
    print("Valid size: ", valid_df['id'].nunique())
    
    # 初始化tokenizer
    tokenizer = Tokenizer(num_classes=len(classes), num_bins=CFG.num_bins,
                          width=CFG.img_size, height=CFG.img_size, max_len=CFG.max_len)
    
    # 设置填充索引
    CFG.pad_idx = tokenizer.PAD_code
    
    # 获取数据加载器
    train_loader, valid_loader = get_loaders(
        train_df, valid_df, tokenizer, CFG.img_size, CFG.batch_size, CFG.max_len, tokenizer.PAD_code)
    
    # 初始化模型
    encoder = Encoder(model_name=CFG.model_name, pretrained=True, out_dim=256)
    decoder = Decoder(vocab_size=tokenizer.vocab_size,encoder_length=CFG.num_patches, dim=256, num_heads=8, num_layers=6)
    

    model = EncoderDecoder(encoder, decoder).to(CFG.device)
    
    # 初始化GRPO训练器
    # 添加缺失的参数到CFG
    CFG.learning_rate = getattr(CFG, 'lr', 1e-4)
    CFG.warmup_ratio = getattr(CFG, 'warmup_ratio', 0.01)
    CFG.supervised_loss_weight = getattr(CFG, 'supervised_loss_weight', 0.5)
    CFG.logging_steps = getattr(CFG, 'logging_steps', 10)
    CFG.output_dir = getattr(CFG, 'output_dir', './outputs')
    CFG.num_train_epochs = getattr(CFG, 'num_train_epochs', 100)
    
    grpo_trainer = Pix2SeqGRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        reward_funcs=[compute_detection_reward],
        args=CFG
    )
    
    # 训练模型
    print("开始GRPO训练...")
    grpo_trainer.train()
    
    print("训练完成！")


if __name__ == "__main__":
    train_pix2seq_with_grpo()