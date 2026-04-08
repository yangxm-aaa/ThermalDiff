import os
import random
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 🔴 修复 matplotlib 后台线程问题
import matplotlib

matplotlib.use('Agg')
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
    "DATA_DIR": "D:/CUHK_others/thermalDiff/dataset_processed_3",
    "OUTPUT_DIR": "./results_3D_ThermalDiffusion_31",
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

    "IMAGE_SIZE": 128,
    "Z_SIZE": 2,
    "EPOCHS": 200,
    "BATCH_SIZE": 8,
    "LR": 2e-4,
    "B1": 0.9, "B2": 0.999,
    "WEIGHT_DECAY": 1e-4,
    "GRAD_CLIP": 1.0,

    # ==================== Diffusion 超参数 ====================
    "TIMESTEPS": 1000,  # 扩散总步数 T
    "BETA_START": 1e-4,  # β 线性调度起始值
    "BETA_END": 0.02,  # β 线性调度终止值
    "SAMPLE_TIMESTEPS": 50,  # DDIM 采样步数（推理加速，原始 DDPM 需 1000 步）
    "TIME_DIM": 256,  # 正弦时间嵌入维度
    "EMA_DECAY": 0.995,  # 指数移动平均衰减率
}


# ==============================================================================
#          1. 高斯扩散过程 (Gaussian Diffusion Scheduler)
# ==============================================================================
class GaussianDiffusion(nn.Module):
    """
    实现前向扩散 q(x_t | x_0) 和反向采样的完整调度器。

    前向过程: q(x_t | x_0) = N(√ᾱ_t · x_0, (1-ᾱ_t) · I)
    训练目标: 让网络 ε_θ(x_t, condition, t) 预测添加的噪声 ε
    采样方式: 支持 DDPM（随机，慢）和 DDIM（确定性，快）
    """

    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.timesteps = timesteps

        # 使用 float64 计算以保证数值精度，最终转为 float32 存储
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # 注册为 buffer（随 .to(device) 自动迁移，不参与梯度计算）
        self.register_buffer('betas', betas.float())
        self.register_buffer('alphas_cumprod', alphas_cumprod.float())
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev.float())
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod).float())
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod).float())
        self.register_buffer('sqrt_recip_alphas', (1.0 / torch.sqrt(alphas)).float())
        self.register_buffer('posterior_variance',
                             (betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)).float())

    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散: 向 x_0 添加噪声得到 x_t。
        x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε, 其中 ε ~ N(0, I)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None, None]
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    @torch.no_grad()
    def ddim_sample(self, model, condition, shape, ddim_steps=50):
        """
        DDIM 采样（确定性，η=0）。
        相比 DDPM 的 T 步随机采样，DDIM 可用远少于 T 的步数完成高质量采样。

        公式: x_{t-1} = √ᾱ_{t-1} · x̂_0 + √(1-ᾱ_{t-1}) · ε_θ(x_t, t)
        其中 x̂_0 = (x_t - √(1-ᾱ_t) · ε_θ) / √ᾱ_t
        """
        device = condition.device
        b = shape[0]

        # 均匀选取时间子序列: [T-1, ..., 0]
        step_indices = torch.linspace(0, self.timesteps - 1, ddim_steps + 1, dtype=torch.long, device=device)
        step_indices = torch.flip(step_indices, [0])  # 从 T → 0

        x = torch.randn(shape, device=device)

        for i in tqdm(range(ddim_steps), desc='DDIM Sampling', leave=False):
            t_cur = step_indices[i]
            t_prev = step_indices[i + 1]

            t_batch = torch.full((b,), t_cur.item(), device=device, dtype=torch.long)
            predicted_noise = model(x, condition, t_batch)

            alpha_t = self.alphas_cumprod[t_cur]
            # 当 t_prev=0 时使用 1.0，确保最终输出 ≈ x̂_0
            alpha_prev = self.alphas_cumprod[t_prev] if t_prev.item() > 0 else torch.tensor(1.0, device=device)

            # 预测干净数据 x̂_0
            x_0_pred = (x - torch.sqrt(1.0 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
            x_0_pred = x_0_pred.clamp(-1.0, 1.0)  # 约束到有效范围

            # DDIM 确定性更新
            x = torch.sqrt(alpha_prev) * x_0_pred + torch.sqrt(1.0 - alpha_prev) * predicted_noise

        return x


# ==============================================================================
#       2. 3D 去噪 U-Net (Denoising U-Net with Time Conditioning)
# ==============================================================================
class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置编码: 将离散时间步 t ∈ {0, ..., T-1} 编码为连续向量"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class DownBlock3D(nn.Module):
    """
    3D 下采样块: Conv3D(stride=(1,2,2)) + GroupNorm + 时间嵌入注入 + SiLU
    stride=(1,2,2) 保持 Z 维度不变，仅在 H/W 方向下采样。
    """

    def __init__(self, in_ch, out_ch, time_dim, normalize=True, dropout=0.0):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1), bias=False)
        self.norm = nn.GroupNorm(min(32, out_ch), out_ch) if normalize else nn.Identity()
        self.act = nn.SiLU()
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv(x)
        h = self.norm(h)
        # 时间嵌入以 addition 方式注入（广播到空间维度）
        h = h + self.time_proj(t_emb)[:, :, None, None, None]
        h = self.act(h)
        return self.drop(h)


class UpBlock3D(nn.Module):
    """
    3D 上采样块: ConvTranspose3D(stride=(1,2,2)) + GroupNorm + 时间嵌入 + SiLU + Skip Connection
    """

    def __init__(self, in_ch, out_ch, time_dim, dropout=0.0):
        super().__init__()
        self.deconv = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1),
                                         bias=False)
        self.norm = nn.GroupNorm(min(32, out_ch), out_ch)
        self.act = nn.SiLU()
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, skip, t_emb):
        h = self.deconv(x)
        h = self.norm(h)
        h = h + self.time_proj(t_emb)[:, :, None, None, None]
        h = self.act(h)
        h = self.drop(h)
        return torch.cat([h, skip], dim=1)


class DenoisingUNet3D(nn.Module):
    """
    条件式 3D U-Net 去噪网络。

    结构与原 GAN 的 Generator3D 高度对应，主要区别:
    1. 输入变为: 含噪温度图(1ch) + 功率图条件(1ch) = 2 通道
    2. 增加正弦时间嵌入，在每个 block 中通过 addition 注入
    3. 增加瓶颈层（带残差连接）增强表达能力
    4. 输出无激活函数（预测的是噪声，范围不受限）
    5. 使用 GroupNorm + SiLU（Diffusion 模型的标准选择）
    """

    def __init__(self, cond_channels=1, out_channels=1, time_dim=256):
        super().__init__()
        in_channels = 1 + cond_channels  # noisy_temp(1) + power_condition(1) = 2

        # 时间嵌入 MLP: sinusoidal → Linear → SiLU → Linear
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        # ===== 编码器（下采样路径）=====
        self.down1 = DownBlock3D(in_channels, 64, time_dim, normalize=False)  # [B, 64, Z, 64, 64]
        self.down2 = DownBlock3D(64, 128, time_dim)  # [B, 128, Z, 32, 32]
        self.down3 = DownBlock3D(128, 256, time_dim)  # [B, 256, Z, 16, 16]
        self.down4 = DownBlock3D(256, 512, time_dim, dropout=0.1)  # [B, 512, Z, 8, 8]

        # ===== 瓶颈层（Bottleneck with Residual）=====
        self.mid_conv1 = nn.Conv3d(512, 512, kernel_size=3, padding=1, bias=False)
        self.mid_norm1 = nn.GroupNorm(32, 512)
        self.mid_time1 = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 512))
        self.mid_act1 = nn.SiLU()
        self.mid_conv2 = nn.Conv3d(512, 512, kernel_size=3, padding=1, bias=False)
        self.mid_norm2 = nn.GroupNorm(32, 512)
        self.mid_time2 = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 512))
        self.mid_act2 = nn.SiLU()

        # ===== 解码器（上采样路径 + 跳跃连接）=====
        self.up1 = UpBlock3D(512, 256, time_dim, dropout=0.1)  # concat d3 → [B, 512, Z, 16, 16]
        self.up2 = UpBlock3D(512, 128, time_dim)  # concat d2 → [B, 256, Z, 32, 32]
        self.up3 = UpBlock3D(256, 64, time_dim)  # concat d1 → [B, 128, Z, 64, 64]

        # ===== 最终输出：预测噪声 ε（无激活函数）=====
        self.final = nn.Sequential(
            nn.GroupNorm(min(32, 128), 128),
            nn.SiLU(),
            nn.ConvTranspose3d(128, out_channels, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1)),
        )

    def forward(self, x_noisy, condition, t):
        """
        Args:
            x_noisy:   [B, 1, Z, H, W] - 含噪温度图 x_t
            condition:  [B, 1, Z, H, W] - 功率图条件 (condition)
            t:          [B]             - 时间步索引
        Returns:
            predicted_noise: [B, 1, Z, H, W] - 预测的噪声 ε_θ
        """
        t_emb = self.time_embed(t)  # [B, time_dim]
        x = torch.cat([x_noisy, condition], dim=1)  # [B, 2, Z, H, W]

        # 编码器
        d1 = self.down1(x, t_emb)  # [B, 64,  Z, H/2,  W/2]
        d2 = self.down2(d1, t_emb)  # [B, 128, Z, H/4,  W/4]
        d3 = self.down3(d2, t_emb)  # [B, 256, Z, H/8,  W/8]
        d4 = self.down4(d3, t_emb)  # [B, 512, Z, H/16, W/16]

        # 瓶颈（带残差连接）
        h = self.mid_conv1(d4)
        h = self.mid_norm1(h)
        h = h + self.mid_time1(t_emb)[:, :, None, None, None]
        h = self.mid_act1(h)
        h = self.mid_conv2(h)
        h = self.mid_norm2(h)
        h = h + self.mid_time2(t_emb)[:, :, None, None, None]
        h = self.mid_act2(h) + d4  # 残差连接

        # 解码器
        u1 = self.up1(h, d3, t_emb)  # [B, 512, Z, H/8,  W/8]
        u2 = self.up2(u1, d2, t_emb)  # [B, 256, Z, H/4,  W/4]
        u3 = self.up3(u2, d1, t_emb)  # [B, 128, Z, H/2,  W/2]

        return self.final(u3)  # [B, 1,   Z, H,    W]


# ==============================================================================
#             3. 指数移动平均 (Exponential Moving Average)
# ==============================================================================
class EMA:
    """
    Exponential Moving Average for model parameters.
    在 Diffusion 模型中，使用 EMA 参数进行推理通常能获得更平滑、更高质量的生成结果。

    更新公式: shadow_param = decay · shadow_param + (1 - decay) · current_param
    """

    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow_params = [p.data.clone() for p in model.parameters()]
        self.collected_params = None

    @torch.no_grad()
    def update(self, model):
        """每次 optimizer.step() 后调用，更新 shadow 参数"""
        for shadow, param in zip(self.shadow_params, model.parameters()):
            shadow.sub_((1.0 - self.decay) * (shadow - param.data))

    def apply(self, model):
        """将 EMA shadow 参数写入模型（评估/保存时使用）"""
        self.collected_params = [p.data.clone() for p in model.parameters()]
        for shadow, param in zip(self.shadow_params, model.parameters()):
            param.data.copy_(shadow)

    def restore(self, model):
        """从 EMA 状态恢复原始训练参数（评估后恢复训练）"""
        if self.collected_params is not None:
            for collected, param in zip(self.collected_params, model.parameters()):
                param.data.copy_(collected)
            self.collected_params = None


# ==============================================================================
#                           4. 数据集类
# ==============================================================================
class TempDataset3D(Dataset):
    def __init__(self, config, mode='train'):
        self.config = config
        self.data_dir = config["DATA_DIR"]
        self.mode = mode

        rng = np.random.RandomState(config["SEED"])
        all_indices = np.arange(config["NUM_SAMPLES"])
        rng.shuffle(all_indices)
        split_idx = int(len(all_indices) * (1 - config["VAL_SPLIT"]))
        self.file_indices = all_indices[:split_idx] if mode == 'train' else all_indices[split_idx:]

        self.power_min, self.power_max = config['POWER_MIN'], config['POWER_MAX']
        self.temp_min, self.temp_max = config['TEMP_MIN'], config['TEMP_MAX']

    def _normalize(self, data, min_val, max_val):
        """
        归一化到 [-1, 1] 范围。
        🔴 关键改动: GAN 版使用 [0,1]+Sigmoid，Diffusion 标准做法是 [-1,1]。
        零中心化使得前向扩散 q(x_T) ≈ N(0,I) 更自然。
        """
        return (data - min_val) / (max_val - min_val + 1e-8) * 2.0 - 1.0

    def inverse_transform_temp(self, data):
        """从 [-1, 1] 反归一化回原始温度范围 (°C)"""
        return (data + 1.0) / 2.0 * (self.temp_max - self.temp_min) + self.temp_min

    def __len__(self):
        return len(self.file_indices)

    def __getitem__(self, idx):
        file_idx = self.file_indices[idx]
        file_path = os.path.join(self.data_dir, f'sample_{file_idx}.pt')
        data = torch.load(file_path)
        power_map_3d, temp_map_3d = data['power'], data['temp']
        power_norm = self._normalize(power_map_3d, self.power_min, self.power_max)
        temp_norm = self._normalize(temp_map_3d, self.temp_min, self.temp_max)
        return power_norm.unsqueeze(0), temp_norm.unsqueeze(0)


# ==============================================================================
#                           5. 训练循环
# ==============================================================================
def train_loop(config, model, diffusion, train_loader, val_dataset):
    seed_everything(config["SEED"])
    # 🔴 使用 fp32 精度，确保扩散过程数值稳定
    accelerator = Accelerator(mixed_precision="no")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["LR"],
        betas=(config["B1"], config["B2"]),
        weight_decay=config["WEIGHT_DECAY"]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["EPOCHS"], eta_min=1e-6
    )

    model, optimizer, train_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, scheduler
    )
    device = accelerator.device

    # 将扩散调度器移到相同设备
    diffusion = diffusion.to(device)

    # 初始化 EMA（作用于 unwrapped model）
    unwrapped_model = accelerator.unwrap_model(model)
    ema = EMA(unwrapped_model, decay=config["EMA_DECAY"])

    best_loss = float('inf')

    for epoch in range(config["EPOCHS"]):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(
            total=len(train_loader),
            disable=not accelerator.is_local_main_process,
            desc=f"Epoch {epoch + 1}/{config['EPOCHS']}"
        )

        for i, (power_maps, real_temps) in enumerate(train_loader):
            optimizer.zero_grad()
            b = power_maps.shape[0]

            # ===== Diffusion 训练核心步骤 =====
            # 1. 随机采样时间步 t ~ Uniform{0, ..., T-1}
            t = torch.randint(0, config["TIMESTEPS"], (b,), device=device, dtype=torch.long)

            # 2. 采样高斯噪声 ε ~ N(0, I)
            noise = torch.randn_like(real_temps)

            # 3. 前向扩散: x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
            noisy_temps = diffusion.q_sample(real_temps, t, noise)

            # 4. 网络预测噪声: ε_θ(x_t, condition, t)
            predicted_noise = model(noisy_temps, power_maps, t)

            # 5. 简单 MSE 损失（噪声预测目标）
            loss = F.mse_loss(predicted_noise, noise)

            # 🔴 NaN/Inf 保护
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n⚠️ Epoch {epoch + 1} Batch {i}: Loss is NaN/Inf, skipping...")
                continue

            accelerator.backward(loss)

            # 🔴 梯度裁剪（Diffusion 模型标准做法）
            accelerator.clip_grad_norm_(model.parameters(), config["GRAD_CLIP"])

            optimizer.step()

            # 更新 EMA shadow 参数
            if accelerator.is_main_process:
                ema.update(unwrapped_model)

            epoch_loss += loss.item()
            num_batches += 1
            progress_bar.update(1)
            progress_bar.set_postfix(loss=f"{loss.item():.6f}")

        progress_bar.close()
        scheduler.step()

        avg_loss = epoch_loss / max(num_batches, 1)

        if accelerator.is_main_process:
            current_lr = scheduler.get_last_lr()[0]
            print(f"\nEpoch {epoch + 1} | Avg Loss: {avg_loss:.6f} | LR: {current_lr:.2e}")

            # 保存最佳模型（使用 EMA 参数）
            if avg_loss < best_loss:
                best_loss = avg_loss
                ema.apply(unwrapped_model)
                torch.save(unwrapped_model.state_dict(),
                           os.path.join(config["OUTPUT_DIR"], "diffusion_3d_best.pth"))
                ema.restore(unwrapped_model)
                print(f"   🌟 Best model saved (loss: {best_loss:.6f})")

            # 定期可视化和保存检查点
            if (epoch + 1) % 10 == 0 or epoch == config["EPOCHS"] - 1:
                ema.apply(unwrapped_model)
                torch.save(unwrapped_model.state_dict(),
                           os.path.join(config["OUTPUT_DIR"], f"diffusion_3d_epoch_{epoch + 1}.pth"))
                visualize_and_save(unwrapped_model, diffusion, val_dataset, config, epoch + 1)
                ema.restore(unwrapped_model)

    if accelerator.is_main_process:
        # 最终保存 EMA 模型
        ema.apply(unwrapped_model)
        torch.save(unwrapped_model.state_dict(),
                   os.path.join(config["OUTPUT_DIR"], "diffusion_3d_final.pth"))
        ema.restore(unwrapped_model)
        print(f"\n🌟 训练完成! Best Loss: {best_loss:.6f}")


# ==============================================================================
#                    6. 报告生成与保存函数
# ==============================================================================
def generate_and_save_report(true_temp_orig, pred_temp_orig, original_sample_idx, epoch_str, config,
                             total_inference_duration_ms):
    epsilon = 1e-8
    absolute_error = np.abs(true_temp_orig - pred_temp_orig)
    percentage_error = absolute_error / (np.abs(true_temp_orig) + epsilon) * 100
    metrics = {
        "RMSE (°C)": np.sqrt(np.mean(np.square(absolute_error))),
        "MAE (°C)": np.mean(absolute_error),
        "MAX Error (°C)": np.max(absolute_error),
        "MAPE (%)": np.mean(percentage_error),
        "PAPE (%)": np.max(percentage_error),
    }

    true_max, true_min = np.max(true_temp_orig), np.min(true_temp_orig)
    pred_max, pred_min = np.max(pred_temp_orig), np.min(pred_temp_orig)

    report_lines = [
        f"最终评估结果报告: (Epoch {epoch_str})",
        f"模型类型: 3D Conditional Diffusion Model (DDIM Sampling, {config['SAMPLE_TIMESTEPS']} steps)",
        f"数据集样本: 验证集第 0 个 (原始文件索引: {original_sample_idx})",
        "\n" + "-" * 55,
        f"{'':<15} | {'真实值':<15} | {'预测':<15}",
        "-" * 55,
        f"{'MAX Temp (°C)':<15} | {true_max:<15.4f} | {pred_max:<15.4f}",
        f"{'MIN Temp (°C)':<15} | {true_min:<15.4f} | {pred_min:<15.4f}",
        "-" * 55,
        "\n评估结果",
        "-" * 50,
        f"{'指标名称':<20} | {'数值':<15}",
        "-" * 50,
    ]
    for name, value in metrics.items():
        report_lines.append(f"{name:<20} | {value:<15.4f}")
    report_lines.append("-" * 50)
    report_lines.extend([
        "\n性能指标",
        "-" * 50,
        f"{'指标名称':<20} | {'数值':<15}",
        "-" * 50,
        f"{'推理耗时 (ms)':<20} | {total_inference_duration_ms:<15.4f}",
        f"{'DDIM 采样步数':<17} | {config['SAMPLE_TIMESTEPS']}",
        "-" * 50,
    ])
    report_lines.extend([
        "\n评估报告说明:",
        "- RMSE: 均方根误差 (Root Mean Squared Error)。",
        "- MAE: 平均绝对误差 (Mean Absolute Error)。",
        "- MAX Error: 最大绝对误差 (Maximum Absolute Error)。",
        "- MAPE: 平均绝对百分比误差 (Mean Absolute Percentage Error)。",
        "- PAPE: 峰值绝对百分比误差 (Peak Absolute Percentage Error)。",
        "- 推理耗时: 包含完整 DDIM 采样循环（多步迭代去噪）的总时间。",
        "- 注意: Diffusion 模型推理需要多步采样，耗时比 GAN 长是正常现象。",
    ])

    report_content = "\n".join(report_lines)
    save_path = os.path.join(config["OUTPUT_DIR"], f"report_epoch_{epoch_str}.txt")
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print(f"📄 详细评估报告已保存至: {save_path}")
    print(
        f"   >> 单样本评估 (Epoch {epoch_str}): MAE = {metrics['MAE (°C)']:.4f}°C | 推理耗时 = {total_inference_duration_ms:.2f}ms")


# ==============================================================================
#                          7. 可视化函数
# ==============================================================================
@torch.no_grad()
def visualize_and_save(model, diffusion, dataset, config, epoch):
    model.eval()
    model.float()
    device = next(model.parameters()).device

    original_sample_idx = dataset.file_indices[0]
    power_sample_norm, temp_sample_norm = dataset[0]
    power_sample_norm = power_sample_norm.unsqueeze(0).to(device, dtype=torch.float32)

    shape = power_sample_norm.shape  # [1, 1, Z, H, W]

    # 计时: DDIM 采样
    start_time = time.time()
    if device.type == 'cuda':
        torch.cuda.synchronize()

    pred_temp_norm = diffusion.ddim_sample(
        model, power_sample_norm, shape,
        ddim_steps=config["SAMPLE_TIMESTEPS"]
    )

    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.time()
    total_inference_duration_ms = (end_time - start_time) * 1000

    # Clamp 到有效范围并反归一化
    pred_temp_norm = pred_temp_norm.clamp(-1.0, 1.0)
    pred_temp_orig = dataset.inverse_transform_temp(pred_temp_norm.squeeze(0).cpu().numpy()).squeeze()
    true_temp_orig = dataset.inverse_transform_temp(temp_sample_norm.cpu().numpy()).squeeze()

    generate_and_save_report(true_temp_orig, pred_temp_orig, original_sample_idx, epoch, config,
                             total_inference_duration_ms)

    error_map = np.abs(true_temp_orig - pred_temp_orig)
    num_rows = config["Z_SIZE"]
    fig = plt.figure(figsize=(16, 4 * num_rows))
    gs_main = GridSpec(num_rows, 5, figure=fig, width_ratios=[20, 1, 20, 20, 1], wspace=0.3, hspace=0.3)
    fig.suptitle(f'3D Thermal Diffusion Model - Epoch {epoch}', fontsize=16)

    for z_idx in range(num_rows):
        vmin = min(true_temp_orig[z_idx].min(), pred_temp_orig[z_idx].min())
        vmax = max(true_temp_orig[z_idx].max(), pred_temp_orig[z_idx].max())

        ax_true = fig.add_subplot(gs_main[z_idx, 0])
        ax_true.imshow(true_temp_orig[z_idx], cmap='jet', vmin=vmin, vmax=vmax)
        ax_true.set_title(f'Ground Truth (Z={z_idx})')
        ax_true.axis('off')
        cax_true = fig.add_subplot(gs_main[z_idx, 1])
        fig.colorbar(ax_true.images[0], cax=cax_true, label='Temp (°C)')

        ax_pred = fig.add_subplot(gs_main[z_idx, 2])
        ax_pred.imshow(pred_temp_orig[z_idx], cmap='jet', vmin=vmin, vmax=vmax)
        ax_pred.set_title(f'Prediction (Z={z_idx})')
        ax_pred.axis('off')

        ax_err = fig.add_subplot(gs_main[z_idx, 3])
        im_err = ax_err.imshow(error_map[z_idx], cmap='Reds')
        ax_err.set_title(f'Error Map (Z={z_idx})\nMax: {error_map[z_idx].max():.2f}°C')
        ax_err.axis('off')
        cax_err = fig.add_subplot(gs_main[z_idx, 4])
        fig.colorbar(im_err, cax=cax_err, label='Error (°C)')

    save_path = os.path.join(config["OUTPUT_DIR"], f"temp_pred_epoch_{epoch}.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ 高质量3D可视化结果已保存至: {save_path}")


# ==============================================================================
#                      🔴 8. 主执行块
# ==============================================================================
def format_duration(seconds):
    if seconds < 0:
        return "0s"
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours > 0: parts.append(f"{hours}h")
    if minutes > 0: parts.append(f"{minutes}m")
    if secs > 0 or not parts: parts.append(f"{secs}s")
    return " ".join(parts)


if __name__ == "__main__":
    script_start_time = time.time()
    seed_everything(CONFIG["SEED"])
    os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)

    if not os.path.exists(CONFIG["DATA_DIR"]) or not os.listdir(CONFIG["DATA_DIR"]):
        print(f"🚨 错误: 预处理数据集目录 '{CONFIG['DATA_DIR']}' 不存在或为空。")
        print("   请先运行 `prepare_dataset_3d.py` 脚本。")
        exit()

    print("\n[1/4] 📥 开始加载预处理好的3D数据集...")
    train_dataset = TempDataset3D(CONFIG, mode='train')
    val_dataset = TempDataset3D(CONFIG, mode='val')
    print(f"✅ 数据集加载成功! 训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["BATCH_SIZE"],
        shuffle=True, num_workers=4, pin_memory=True
    )

    print("\n[2/4] 🔧 初始化 3D Conditional Diffusion Model...")
    model = DenoisingUNet3D(
        cond_channels=1, out_channels=1,
        time_dim=CONFIG["TIME_DIM"]
    )
    diffusion = GaussianDiffusion(
        timesteps=CONFIG["TIMESTEPS"],
        beta_start=CONFIG["BETA_START"],
        beta_end=CONFIG["BETA_END"]
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Denoising UNet3D 初始化成功! 总参数量: {num_params / 1e6:.2f}M")
    print(f"✅ Diffusion Schedule: T={CONFIG['TIMESTEPS']}, β=[{CONFIG['BETA_START']}, {CONFIG['BETA_END']}]")
    print(f"✅ DDIM 采样步数: {CONFIG['SAMPLE_TIMESTEPS']}, EMA 衰减率: {CONFIG['EMA_DECAY']}")

    print(f"\n[3/4] 🚀 检查训练配置...")
    print(f"   - 结果将保存至: {CONFIG['OUTPUT_DIR']}")
    print(f"   - Batch Size: {CONFIG['BATCH_SIZE']}, Epochs: {CONFIG['EPOCHS']}")
    print(f"   - Learning Rate: {CONFIG['LR']}, Weight Decay: {CONFIG['WEIGHT_DECAY']}")
    print(f"   - Gradient Clipping: {CONFIG['GRAD_CLIP']}")

    print("\n[4/4] 🏃‍♂️ 开始训练循环...")
    train_loop(CONFIG, model, diffusion, train_loader, val_dataset)
    print("\n🎉 训练完成！")

    script_end_time = time.time()
    total_runtime_seconds = script_end_time - script_start_time
    formatted_runtime = format_duration(total_runtime_seconds)

    print("\n" + "=" * 60)
    print("🎉🎉🎉 全部任务执行完毕! 🎉🎉🎉")
    print(f"总运行时间 (Total Runtime): {formatted_runtime} ({total_runtime_seconds:.2f} 秒)")
    print(f"所有结果已保存在: {CONFIG['OUTPUT_DIR']}")
    print("=" * 60)