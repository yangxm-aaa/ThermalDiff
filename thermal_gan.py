import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 🔴 修复 matplotlib 后台线程问题
import matplotlib
matplotlib.use('Agg')  # 使用无 GUI 的后端
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from tqdm import tqdm
from accelerate import Accelerator

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✅ 所有随机种子已设置为: {seed}")

# ==============================================================================
#                                 统一配置中心
# ==============================================================================
CONFIG = {
    "SEED": 42,
    "DATA_DIR": "D:/CUHK_others/thermalDiff/dataset_processed_3", # 使用预处理后的数据
    "OUTPUT_DIR": "./results_3D_ThermGAN_replication_3",
    "NUM_SAMPLES": 1000,
    "VAL_SPLIT": 0.1,

    # Design 1: dataset_processed
    # 'POWER_MIN': 19114872.0, 'POWER_MAX': 328455716864.0,
    # 'TEMP_MIN': 72.07559967041016, 'TEMP_MAX': 127.23805236816406,

    # Design 2: dataset_processed_2
    # 'POWER_MIN': 99999997952.0, 'POWER_MAX': 299984683008.0,
    # 'TEMP_MIN': 102.82749938964844, 'TEMP_MAX': 122.54859161376953,

    # Design 3: dataset_processed_3 (当前激活)
    'POWER_MIN': 0.0, 'POWER_MAX': 299998216192.0,
    'TEMP_MIN': 91.56369018554688, 'TEMP_MAX': 117.75196075439453,

    "IMAGE_SIZE": 128, # 假设您的数据是128x128
    "Z_SIZE": 2,
    "EPOCHS": 200,   # 统一为200 epochs，与其他模型一致
    "BATCH_SIZE": 8,
    "LR_G": 5e-5,  # 🔴 降低学习率防止梯度爆炸（新数据集温度范围小）
    "LR_D": 5e-5,  # 🔴 降低判别器学习率
    "B1": 0.5, "B2": 0.999,
    
    # 损失权重
    "L1_LAMBDA": 80.0,  # 🔴 从50进一步增加到80，更强的像素级约束 → 更低MAE
    "GP_LAMBDA": 5.0,   # 🔴 降低梯度惩罚，减少对判别器的约束
    "N_CRITIC": 3,      # 🔴 减少判别器训练次数，防止判别器过强
}

# ==============================================================================
#                      1. 3D GAN 模型定义
# ==============================================================================
# --- 3D 生成器 (3D U-Net 结构) ---
class UNetDown3D(nn.Module):
    def __init__(self, in_size, out_size, normalize=True, dropout=0.0):
        super(UNetDown3D, self).__init__()
        layers = [nn.Conv3d(in_size, out_size, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1), bias=False)]
        if normalize: layers.append(nn.InstanceNorm3d(out_size, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout: layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x): return self.model(x)

class UNetUp3D(nn.Module):
    def __init__(self, in_size, out_size, dropout=0.0):
        super(UNetUp3D, self).__init__()
        layers = [
            nn.ConvTranspose3d(in_size, out_size, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.InstanceNorm3d(out_size, affine=True),
            nn.ReLU(inplace=True),
        ]
        if dropout: layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x, skip_input):
        x = self.model(x)
        x = torch.cat((x, skip_input), 1)
        return x

class Generator3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(Generator3D, self).__init__()
        # 下采样路径 (Encoder)
        self.down1 = UNetDown3D(in_channels, 64, normalize=False)
        self.down2 = UNetDown3D(64, 128)
        self.down3 = UNetDown3D(128, 256)
        self.down4 = UNetDown3D(256, 512, dropout=0.5)
        
        # 上采样路径 (Decoder) - 修正通道数
        # up1: 输入512, 输出256, concat后512
        self.up1 = UNetUp3D(512, 256, dropout=0.5)
        # up2: 输入512(concat后), 输出128, concat后256
        self.up2 = UNetUp3D(512, 128)  # 输入是concat后的512
        # up3: 输入256(concat后), 输出64, concat后128  
        self.up3 = UNetUp3D(256, 64)   # 输入是concat后的256
        
        # 最终输出层: 输入128(concat后)
        self.final = nn.Sequential(
            nn.ConvTranspose3d(128, out_channels, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.Sigmoid(),  # 🔴 改用 Sigmoid，输出 [0, 1] 范围，避免 Tanh 饱和
        )
    def forward(self, x):
        d1 = self.down1(x)      # [B, 64, Z, H, W]
        d2 = self.down2(d1)     # [B, 128, Z, H/2, W/2]
        d3 = self.down3(d2)     # [B, 256, Z, H/4, W/4]
        d4 = self.down4(d3)     # [B, 512, Z, H/8, W/8]
        u1 = self.up1(d4, d3)   # [B, 512, Z, H/4, W/4] (256+256)
        u2 = self.up2(u1, d2)   # [B, 256, Z, H/2, W/2] (128+128)
        u3 = self.up3(u2, d1)   # [B, 128, Z, H, W] (64+64)
        return self.final(u3)

# --- 3D 判别器 (3D PatchGAN 结构) ---
class Discriminator3D(nn.Module):
    def __init__(self, in_channels=1):
        super(Discriminator3D, self).__init__()
        def block(in_filters, out_filters, normalization=True):
            layers = [nn.Conv3d(in_filters, out_filters, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=1)]
            if normalization: layers.append(nn.InstanceNorm3d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.model = nn.Sequential(
            *block(in_channels * 2, 64, normalization=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.Conv3d(512, 1, kernel_size=(2, 4, 4), padding=1, bias=False)
        )
    def forward(self, img_A, img_B):
        img_input = torch.cat((img_A, img_B), 1)
        return self.model(img_input)

# ==============================================================================
#                       2. 数据集类
# ==============================================================================
class TempDataset3D(Dataset):
    def __init__(self, config, mode='train'):
        self.config, self.data_dir, self.mode = config, config["DATA_DIR"], mode
        rng = np.random.RandomState(config["SEED"])
        all_indices = np.arange(config["NUM_SAMPLES"])
        rng.shuffle(all_indices)
        split_idx = int(len(all_indices) * (1 - config["VAL_SPLIT"]))
        self.file_indices = all_indices[:split_idx] if mode == 'train' else all_indices[split_idx:]
        self.power_min, self.power_max = config['POWER_MIN'], config['POWER_MAX']
        self.temp_min, self.temp_max = config['TEMP_MIN'], config['TEMP_MAX']
    
    def _normalize(self, data, min_val, max_val):
        """归一化到 [0, 1] 范围（配合 Sigmoid）"""
        return (data - min_val) / (max_val - min_val)
    
    def inverse_transform_temp(self, data):
        """从 [0, 1] 反归一化到原始温度范围"""
        return data * (self.temp_max - self.temp_min) + self.temp_min
    def __len__(self): return len(self.file_indices)
    def __getitem__(self, idx):
        file_idx = self.file_indices[idx]
        file_path = os.path.join(self.data_dir, f'sample_{file_idx}.pt')
        data = torch.load(file_path)
        power_map_3d, temp_map_3d = data['power'], data['temp']
        power_norm = self._normalize(power_map_3d, self.power_min, self.power_max)
        temp_norm = self._normalize(temp_map_3d, self.temp_min, self.temp_max)
        return power_norm.unsqueeze(0), temp_norm.unsqueeze(0)

# ==============================================================================
#                           3. WGAN-GP 损失函数
# ==============================================================================
def compute_gradient_penalty(D, real_samples, fake_samples, condition, device):
    alpha = torch.rand(real_samples.size(0), 1, 1, 1, 1, device=device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates, condition)
    fake = torch.ones(d_interpolates.size(), device=device, requires_grad=False)
    gradients = torch.autograd.grad(outputs=d_interpolates, inputs=interpolates, grad_outputs=fake, create_graph=True, retain_graph=True, only_inputs=True)[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

# ==============================================================================
#                       4. 训练循环
# ==============================================================================
def train_loop(config, generator, discriminator, train_loader, val_dataset):
    seed_everything(config["SEED"])
    # 🔴 使用 fp32 精度，避免 fp16 导致的数值不稳定
    accelerator = Accelerator(mixed_precision="no")
    optimizer_G = optim.Adam(generator.parameters(), lr=config["LR_G"], betas=(config["B1"], config["B2"]))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=config["LR_D"], betas=(config["B1"], config["B2"]))
    criterion_pixelwise = nn.L1Loss()
    generator, discriminator, optimizer_G, optimizer_D, train_loader = accelerator.prepare(generator, discriminator, optimizer_G, optimizer_D, train_loader)
    device = accelerator.device
    
    for epoch in range(config["EPOCHS"]):
        generator.train(); discriminator.train()
        progress_bar = tqdm(total=len(train_loader), disable=not accelerator.is_local_main_process, desc=f"Epoch {epoch+1}/{config['EPOCHS']}")
        for i, (power_maps, real_temps) in enumerate(train_loader):
            # 训练判别器
            optimizer_D.zero_grad()
            fake_temps = generator(power_maps)
            real_validity = discriminator(real_temps, power_maps)
            fake_validity = discriminator(fake_temps.detach(), power_maps)
            gradient_penalty = compute_gradient_penalty(discriminator, real_temps, fake_temps, power_maps, device)
            d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + config["GP_LAMBDA"] * gradient_penalty
            
            # 🔴 检查 NaN 并跳过（数值稳定性保护）
            if torch.isnan(d_loss) or torch.isinf(d_loss):
                print(f"\n⚠️ Epoch {epoch+1} Batch {i}: D_loss is NaN/Inf, skipping...")
                continue
            
            accelerator.backward(d_loss); optimizer_D.step()

            # 训练生成器
            if i % config["N_CRITIC"] == 0:
                optimizer_G.zero_grad()
                fake_temps_for_g = generator(power_maps)
                fake_validity_for_g = discriminator(fake_temps_for_g, power_maps)
                g_adv_loss = -torch.mean(fake_validity_for_g)
                g_pixel_loss = criterion_pixelwise(fake_temps_for_g, real_temps)
                g_loss = g_adv_loss + config["L1_LAMBDA"] * g_pixel_loss
                
                # 🔴 检查 NaN 并跳过
                if torch.isnan(g_loss) or torch.isinf(g_loss):
                    print(f"\n⚠️ Epoch {epoch+1} Batch {i}: G_loss is NaN/Inf, skipping...")
                    continue
                
                accelerator.backward(g_loss); optimizer_G.step()
            
            progress_bar.update(1)
            progress_bar.set_postfix(D_loss=d_loss.item(), G_loss=g_loss.item() if 'g_loss' in locals() else 0)

        if accelerator.is_main_process:
            print(f"\nEpoch {epoch+1} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
            unwrapped_generator = accelerator.unwrap_model(generator)
            if (epoch + 1) % 10 == 0 or epoch == config["EPOCHS"] - 1:
                torch.save(unwrapped_generator.state_dict(), os.path.join(config["OUTPUT_DIR"], f"thermgan_3d_generator_epoch_{epoch+1}.pth"))
                visualize_and_save(unwrapped_generator, val_dataset, config, epoch + 1)
    
    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(generator).state_dict(), os.path.join(config["OUTPUT_DIR"], "thermgan_3d_generator_best.pth"))
        print(f"🌟 最终模型已保存 (thermgan_3d_generator_best.pth)")

# ==============================================================================
#                      5. 报告生成与保存函数
# ==============================================================================
def generate_and_save_report(true_temp_orig, pred_temp_orig, original_sample_idx, epoch_str, config, total_inference_duration_ms):
    epsilon = 1e-8
    absolute_error = np.abs(true_temp_orig - pred_temp_orig)
    percentage_error = absolute_error / (np.abs(true_temp_orig) + epsilon) * 100
    metrics = {"RMSE (°C)": np.sqrt(np.mean(np.square(absolute_error))), "MAE (°C)": np.mean(absolute_error), "MAX Error (°C)": np.max(absolute_error), "MAPE (%)": np.mean(percentage_error), "PAPE (%)": np.max(percentage_error)}
    true_max, true_min = np.max(true_temp_orig), np.min(true_temp_orig); pred_max, pred_min = np.max(pred_temp_orig), np.min(pred_temp_orig)
    report_lines = [f"最终评估结果报告: (Epoch {epoch_str})", f"数据集样本: 验证集第 0 个 (原始文件索引: {original_sample_idx})", "\n" + "-"*55, f"{'':<15} | {'真实值':<15} | {'预测':<15}", "-"*55, f"{'MAX Temp (°C)':<15} | {true_max:<15.4f} | {pred_max:<15.4f}", f"{'MIN Temp (°C)':<15} | {true_min:<15.4f} | {pred_min:<15.4f}", "-"*55, "\n评估结果", "-"*50, f"{'指标名称':<20} | {'数值':<15}", "-"*50]
    for name, value in metrics.items(): report_lines.append(f"{name:<20} | {value:<15.4f}")
    report_lines.append("-" * 50)
    report_lines.extend(["\n性能指标", "-"*50, f"{'指标名称':<20} | {'数值':<15}", "-"*50, f"{'推理耗时 (ms)':<20} | {total_inference_duration_ms:<15.4f}", "-"*50])
    report_lines.extend(["\n评估报告说明:", "- RMSE: 均方根误差 (Root Mean Squared Error)。", "- MAE: 平均绝对误差 (Mean Absolute Error)。", "- MAX Error: 最大绝对误差 (Maximum Absolute Error)。", "- MAPE: 平均绝对百分比误差 (Mean Absolute Percentage Error)。", "- PAPE: 峰值绝对百分比误差 (Peak Absolute Percentage Error)。", "- 推理耗时: 生成一个完整3D样本的模型核心计算(model forward pass)时间。"])
    report_content = "\n".join(report_lines)
    report_filename = f"report_epoch_{epoch_str}.txt"
    save_path = os.path.join(config["OUTPUT_DIR"], report_filename)
    with open(save_path, 'w', encoding='utf-8') as f: f.write(report_content)
    print(f"📄 详细评估报告已保存至: {save_path}"); print(f"   >> 单样本评估 (Epoch {epoch_str}): MAE = {metrics['MAE (°C)']:.4f}°C | 推理耗时 = {total_inference_duration_ms:.2f}ms")

# ==============================================================================
#                       6. 可视化函数
# ==============================================================================
@torch.no_grad()
def visualize_and_save(model, dataset, config, epoch):
    model.eval()
    # 强制模型在CPU或GPU上使用全精度(fp32)进行评估
    model.float() 
    device = next(model.parameters()).device
    
    original_sample_idx = dataset.file_indices[0]
    power_sample_norm, temp_sample_norm = dataset[0]
    # 确保输入数据也是fp32，并添加 batch 维度
    power_sample_norm = power_sample_norm.unsqueeze(0).to(device, dtype=torch.float32) 
    
    start_inference_time = time.time()
    if device.type == 'cuda': torch.cuda.synchronize()
    
    # 在全精度下运行模型
    pred_temp_norm = model(power_sample_norm)

    if device.type == 'cuda': torch.cuda.synchronize()
    end_inference_time = time.time()
    total_inference_duration_ms = (end_inference_time - start_inference_time) * 1000

    # 移除 batch 维度并转换回原始温度
    pred_temp_orig = dataset.inverse_transform_temp(pred_temp_norm.squeeze(0).cpu().numpy()).squeeze()
    true_temp_orig = dataset.inverse_transform_temp(temp_sample_norm.cpu().numpy()).squeeze()

    
    generate_and_save_report(true_temp_orig, pred_temp_orig, original_sample_idx, epoch, config, total_inference_duration_ms)
    
    error_map = np.abs(true_temp_orig - pred_temp_orig)
    num_rows = config["Z_SIZE"]
    fig = plt.figure(figsize=(16, 4 * num_rows))
    gs_main = GridSpec(num_rows, 5, figure=fig, width_ratios=[20, 1, 20, 20, 1], wspace=0.3, hspace=0.3)
    fig.suptitle(f'3D ThermGAN Replication - Epoch {epoch}', fontsize=16)

    for z_idx in range(num_rows):
        plot_row_idx = z_idx
        vmin = min(true_temp_orig[z_idx].min(), pred_temp_orig[z_idx].min())
        vmax = max(true_temp_orig[z_idx].max(), pred_temp_orig[z_idx].max())
        
        ax_true = fig.add_subplot(gs_main[plot_row_idx, 0]); ax_true.imshow(true_temp_orig[z_idx], cmap='jet', vmin=vmin, vmax=vmax); ax_true.set_title(f'Ground Truth (Z={z_idx})'); ax_true.axis('off')
        cax_true = fig.add_subplot(gs_main[plot_row_idx, 1]); fig.colorbar(ax_true.images[0], cax=cax_true, label='Temp (°C)')
        
        ax_pred = fig.add_subplot(gs_main[plot_row_idx, 2]); ax_pred.imshow(pred_temp_orig[z_idx], cmap='jet', vmin=vmin, vmax=vmax); ax_pred.set_title(f'Prediction (Z={z_idx})'); ax_pred.axis('off')
        
        ax_err = fig.add_subplot(gs_main[plot_row_idx, 3]); im_err = ax_err.imshow(error_map[z_idx], cmap='Reds'); ax_err.set_title(f'Error Map (Z={z_idx})\nMax: {error_map[z_idx].max():.2f}°C'); ax_err.axis('off')
        cax_err = fig.add_subplot(gs_main[plot_row_idx, 4]); fig.colorbar(im_err, cax=cax_err, label='Error (°C)')
        
    save_path = os.path.join(config["OUTPUT_DIR"], f"temp_pred_epoch_{epoch}.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight'); plt.close(fig)
    print(f"✅ 高质量3D可视化结果已保存至: {save_path}")

# ==============================================================================
#                 🔴 7. 主执行块
# ==============================================================================
def format_duration(seconds):
    if seconds < 0: return "0s"
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600); minutes, secs = divmod(rem, 60)
    parts = [f"{h}h" for h in [hours] if h > 0] + [f"{m}m" for m in [minutes] if m > 0] + [f"{s}s" for s in [secs] if s > 0 or not parts]
    return " ".join(parts)

if __name__ == "__main__":
    script_start_time = time.time()
    seed_everything(CONFIG["SEED"]); os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
    
    if not os.path.exists(CONFIG["DATA_DIR"]) or not os.listdir(CONFIG["DATA_DIR"]):
        print(f"🚨 错误: 预处理数据集目录 '{CONFIG['DATA_DIR']}' 不存在或为空。")
        print("   请先运行 `prepare_dataset_3d.py` 脚本。")
        exit()

    print("\n[1/4] 📥 开始加载预处理好的3D数据集...")
    train_dataset = TempDataset3D(CONFIG, mode='train'); val_dataset = TempDataset3D(CONFIG, mode='val')
    print(f"✅ 数据集加载成功! 训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=4, pin_memory=True)
    
    print("\n[2/4] 🔧 初始化 3D Generator 和 3D Discriminator 模型...")
    generator = Generator3D(in_channels=1, out_channels=1)
    discriminator = Discriminator3D(in_channels=1)
    num_params_g = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    num_params_d = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    print(f"✅ 3D生成器初始化成功! 总参数量: {num_params_g / 1e6:.2f}M")
    print(f"✅ 3D判别器初始化成功! 总参数量: {num_params_d / 1e6:.2f}M")
    
    print("\n[3/4] 🚀 检查训练配置..."); 
    print(f"   - 结果将保存至: {CONFIG['OUTPUT_DIR']}")
    print(f"   - Batch Size: {CONFIG['BATCH_SIZE']}, Epochs: {CONFIG['EPOCHS']}")
    print(f"   - L1 损失权重: {CONFIG['L1_LAMBDA']}, GP 损失权重: {CONFIG['GP_LAMBDA']}")
    
    print("\n[4/4] 🏃‍♂️ 开始训练循环...")
    train_loop(CONFIG, generator, discriminator, train_loader, val_dataset)
    print("\n🎉 训练完成！")

    script_end_time = time.time()
    total_runtime_seconds = script_end_time - script_start_time
    formatted_runtime = format_duration(total_runtime_seconds)
    
    print("\n" + "="*60)
    print("🎉🎉🎉 全部任务执行完毕! 🎉🎉🎉")
    print(f"总运行时间 (Total Runtime): {formatted_runtime} ({total_runtime_seconds:.2f} 秒)")
    print(f"所有结果已保存在: {CONFIG['OUTPUT_DIR']}")
    print("="*60)