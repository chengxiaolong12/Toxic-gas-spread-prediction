import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm


# ===================================================================
#
#                       SECTION 1（纯CNN提取）: DATA LOADING
#
# ===================================================================

def load_meteorological_data(meteo_file, n_cases, n_timesteps=60):
    """加载气象数据并处理为序列形式。"""
    df = pd.read_excel(meteo_file, engine='openpyxl').astype(np.float32)
    all_seq = []
    for _, row in df.iterrows():
        wd1, ws1 = row[0], row[1]
        seq = np.zeros((n_timesteps, 2), dtype=np.float32)
        seq[:, 0], seq[:, 1] = wd1, ws1
        all_seq.append(seq)
    print(f"气象序列已处理：{len(all_seq)} 个案例 × {n_timesteps} 步")
    return all_seq[:n_cases]


def load_source_data(meteo_file, n_cases, n_timesteps=60):
    """加载泄漏源数据并处理为序列形式。"""
    df = pd.read_excel(meteo_file, engine='openpyxl').astype(np.float32)
    all_seq = []
    for _, row in df.iterrows():
        x, y, duration, rate = row[7], row[8], int(row[9]), row[10]
        seq = np.zeros((n_timesteps, 4), dtype=np.float32)
        seq[:, 0], seq[:, 1], seq[:, 2] = x, y, duration
        seq[:duration, 3] = rate
        all_seq.append(seq)
    print(f"源序列已处理：{len(all_seq)} 个案例 × {n_timesteps} 步")
    return all_seq[:n_cases]


def load_concentration_data(base_path, case_num, n_timesteps=60):
    """加载单个案例的浓度数据，并进行分级处理。"""
    all_data = []
    for t in range(1, n_timesteps + 1):
        filename = os.path.join(base_path, f'{case_num}_{t}_10m.txt')
        data_2d = np.loadtxt(filename, dtype=np.float32)
        transformed = np.zeros_like(data_2d)
        transformed[(data_2d > 10) & (data_2d <= 100)] = 1
        transformed[(data_2d > 100) & (data_2d <= 588)] = 2
        transformed[(data_2d > 588) & (data_2d <= 2000)] = 3
        transformed[(data_2d > 2000) & (data_2d <= 5880)] = 4
        transformed[(data_2d > 5880) & (data_2d <= 49000)] = 5
        transformed[data_2d > 49000] = 6
        all_data.append(transformed)
    return np.stack(all_data, axis=0)


def load_all_cases(root_path, meteo_file, n_cases, n_timesteps=60):
    """加载所有案例的气象、源和浓度数据。"""
    all_cases_meteo = load_meteorological_data(meteo_file, n_cases, n_timesteps)
    all_cases_source = load_source_data(meteo_file, n_cases, n_timesteps)
    loaded_data = []
    for case_idx in tqdm(range(n_cases), desc="加载案例数据"):
        case_num = case_idx + 1
        case_path = os.path.join(root_path, f'清徐{case_num}\\拼接数据')
        try:
            case_conc_data = load_concentration_data(case_path, case_num, n_timesteps)
            loaded_data.append({
                'concentration': case_conc_data,
                'meteorological': all_cases_meteo[case_idx],
                'source': all_cases_source[case_idx]
            })
        except Exception as e:
            print(f"\n加载案例{case_num}失败: {str(e)}")
            continue
    return loaded_data


def prepare_train_data(all_cases_data):
    """将加载的数据转换为模型训练所需的 numpy 数组。"""
    X_meteo, X_source, y = [], [], []
    for case in all_cases_data:
        X_meteo.append(case['meteorological'])
        X_source.append(case['source'])
        y.append(case['concentration'])
    return np.array(X_meteo), np.array(X_source), np.array(y)


# ===================================================================
#
#                  SECTION 2: PYTORCH DATASET CLASS
#
# ===================================================================

class CustomDataset(Dataset):
    """用于加载气象、源和浓度数据的 PyTorch 数据集。"""

    def __init__(self, X_meteo, X_source, y):
        self.X_meteo = X_meteo
        self.X_source = X_source
        self.y = y

    def __len__(self):
        return len(self.X_meteo)

    def __getitem__(self, idx):
        return self.X_meteo[idx], self.X_source[idx], self.y[idx]


# ===================================================================
#
#           SECTION 3: OPTIMIZED AND FIXED VAE MODULE
#
# ===================================================================

class VAEEncoder(nn.Module):
    """VAE编码器 (已增加容量和BatchNorm)。"""

    def __init__(self, in_channels, latent_dim):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.fc_mu = nn.Linear(512 * 6 * 6, latent_dim)
        self.fc_logvar = nn.Linear(512 * 6 * 6, latent_dim)

    def forward(self, x_flat):
        features = self.convs(x_flat).view(x_flat.size(0), -1)
        mu = self.fc_mu(features)
        logvar = self.fc_logvar(features)
        return mu, logvar


class VAEDecoder(nn.Module):
    """VAE解码器 (已增加容量和BatchNorm)。"""

    def __init__(self, latent_dim, out_channels=1):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 6 * 6)
        self.deconvs = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, out_channels, kernel_size=4, stride=2, padding=1), nn.Sigmoid()
        )

    def forward(self, z):
        x = self.fc(z).view(z.size(0), 512, 6, 6)
        return self.deconvs(x)


class VAE(nn.Module):
    """变分自编码器模型，结合编码器和解码器。"""

    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = VAEEncoder(in_channels=1, latent_dim=latent_dim)
        self.decoder = VAEDecoder(latent_dim, out_channels=1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        B, T, H, W = x.shape
        x_flat = x.view(B * T, 1, H, W)
        mu, logvar = self.encoder(x_flat)
        z = self.reparameterize(mu, logvar)
        recon_x_flat = self.decoder(z)
        recon_x = recon_x_flat.view(B, T, H, W)
        return recon_x, mu, logvar


def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    """VAE 的损失函数 (支持beta-VAE)。"""
    MSE = F.mse_loss(recon_x, x, reduction='mean')
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + beta * KLD, MSE, KLD


# ===================================================================
#
#               SECTION 4: MAIN PREDICTION MODEL
#
# ===================================================================

class SimpleCNN(nn.Module):
    """用于提取气象和源数据序列特征的简单一维卷积网络。"""

    def __init__(self, in_channels):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1), nn.LeakyReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.LeakyReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.convs(x.permute(0, 2, 1)).permute(0, 2, 1)


class SpatioTemporalLSTM(nn.Module):
    """时空LSTM模块，处理特征序列并映射到潜在空间。"""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.latent_proj = nn.Linear(2 * hidden_dim, latent_dim)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.latent_proj(lstm_out)


class LatentSpacePredictionModel(nn.Module):
    """主预测模型，结合 CNN 和 LSTM，预测潜在空间向量。"""

    def __init__(self, latent_dim, seq_len=60):
        super().__init__()
        self.seq_len = seq_len
        self.meteo_cnn = SimpleCNN(2)
        self.xy_mlp = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(inplace=True), nn.Linear(64, 64))
        self.source_cnn_dynamic = SimpleCNN(2)
        self.lstm = SpatioTemporalLSTM(128 + 128 + 64, 128, latent_dim)

    def forward(self, meteo_x, source_x):
        xy_coords = source_x[:, 0, :2]
        xy_feat_repeated = self.xy_mlp(xy_coords).unsqueeze(1).repeat(1, self.seq_len, 1)
        dynamic_source_feat_seq = self.source_cnn_dynamic(source_x[:, :, 2:])
        meteo_feat_seq = self.meteo_cnn(meteo_x)
        combined_seq = torch.cat([meteo_feat_seq, dynamic_source_feat_seq, xy_feat_repeated], dim=-1)
        return self.lstm(combined_seq)


# ===================================================================
#
#                  SECTION 5: METRICS AND LOSSES
#
# ===================================================================

def dilate_mask(mask):
    return F.max_pool2d(F.pad(mask, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1)


def erode_mask(mask):
    return -F.max_pool2d(-F.pad(mask, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1)


def get_boundary_map(concentration):
    B, T, H, W = concentration.shape
    mask_flat = concentration.view(B * T, 1, H, W)
    dilated = dilate_mask(mask_flat)
    eroded = erode_mask(mask_flat)
    return (dilated - eroded).clamp(min=0.0, max=1.0).view(B, T, H, W)


class WeightedLoss(nn.Module):
    """自定义加权损失函数，用于评估重构后的浓度图。"""

    def __init__(self, epsilon=1e-6, max_weight=3.0, reg_weight=1.0, boundary_weight=0.2):
        super().__init__()
        self.epsilon, self.max_weight = epsilon, max_weight
        self.reg_weight, self.boundary_weight = reg_weight, boundary_weight

    def forward(self, outputs, targets):
        weights = torch.clamp(1.0 / (targets + self.epsilon), min=1.0, max=self.max_weight)
        weighted_mse = torch.mean(weights * (outputs - targets) ** 2)
        bnd_pred, bnd_gt = get_boundary_map(outputs), get_boundary_map(targets)
        boundary_loss = F.mse_loss(bnd_pred, bnd_gt)
        total_loss = (self.reg_weight * weighted_mse) + (self.boundary_weight * boundary_loss)
        return total_loss, weighted_mse, boundary_loss


# ===================================================================
#
#                 SECTION 6: TRAINING FUNCTIONS
#
# ===================================================================

def train_vae(vae_model, y_data_tensor, n_epochs, batch_size, n_timesteps, device, kl_annealing_epochs):
    """训练 VAE 模型 (已优化，引入KL退火和独立图像训练)。"""
    vae_optimizer = optim.Adam(vae_model.parameters(), lr=1e-4)

    y_images = y_data_tensor.view(-1, 1, y_data_tensor.shape[2], y_data_tensor.shape[3])
    vae_dataset = torch.utils.data.TensorDataset(y_images)
    vae_loader = DataLoader(vae_dataset, batch_size=batch_size * n_timesteps, shuffle=True, num_workers=2,
                            pin_memory=True)

    print("------- 开始训练 VAE (优化版) -------")
    history = {'recon_loss': [], 'kld_loss': [], 'total_loss': []}

    for epoch in range(1, n_epochs + 1):
        vae_model.train()
        total_recon_loss, total_kld_loss, total_loss = 0, 0, 0

        beta = min(1.0, epoch / kl_annealing_epochs)

        progress_bar = tqdm(vae_loader, desc=f"VAE Epoch {epoch}/{n_epochs} | β={beta:.2f}")
        for (batch_y,) in progress_bar:
            # ******** START: FIX ********
            # batch_y 的形状是 (N, 1（纯CNN提取）, H, W)。我们将其看作 (B=N, T=1（纯CNN提取）, H, W)
            # 直接传递给 vae_model，不再使用 .unsqueeze(1（纯CNN提取）)
            batch_y = batch_y.to(device)
            # ******** END: FIX ********

            vae_optimizer.zero_grad()
            recon_batch_y, mu, logvar = vae_model(batch_y)

            loss, recon_loss, kld_loss = vae_loss_function(recon_batch_y, batch_y, mu, logvar, beta=beta)
            loss.backward()
            vae_optimizer.step()

            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kld_loss += kld_loss.item()
            progress_bar.set_postfix(Recon=f"{recon_loss.item():.4f}", KLD=f"{kld_loss.item():.4f}")

        avg_loss = total_loss / len(vae_loader)
        avg_recon_loss = total_recon_loss / len(vae_loader)
        avg_kld_loss = total_kld_loss / len(vae_loader)
        history['total_loss'].append(avg_loss);
        history['recon_loss'].append(avg_recon_loss);
        history['kld_loss'].append(avg_kld_loss)
        print(f"VAE Epoch {epoch}: Total={avg_loss:.4f}, Recon={avg_recon_loss:.4f}, KLD={avg_kld_loss:.4f}")

    print("------- VAE 训练完成 -------")

    plt.figure(figsize=(10, 5))
    plt.plot(history['recon_loss'], label='Reconstruction MSE Loss', color='blue')
    plt.plot(history['kld_loss'], label='KL Divergence Loss', color='red')
    plt.plot(history['total_loss'], label='Total Weighted Loss', color='green', linestyle='--')
    plt.title('Optimized VAE Training Losses');
    plt.xlabel('Epoch');
    plt.ylabel('Loss')
    plt.legend();
    plt.grid(True);
    plt.savefig("optimized_vae_loss_curve.png");
    plt.show()

    torch.save(vae_model.state_dict(), 'vae_model_optimized.pth')
    print("✓ 优化后的 VAE 模型已保存至 vae_model_optimized.pth")
    return vae_model


def train_main_model(main_model, vae_model, train_loader, val_loader, n_epochs, device, optimizer, latent_dim):
    """训练主预测模型。"""
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    print("------- 开始训练主模型 (Latent Space Prediction) -------")
    for epoch in range(1, n_epochs + 1):
        main_model.train()
        running_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Main Model Epoch {epoch}/{n_epochs}")
        for batch_meteo, batch_source, batch_y in progress_bar:
            batch_meteo, batch_source, batch_y = batch_meteo.to(device), batch_source.to(device), batch_y.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                target_mu, _ = vae_model.encoder(batch_y.view(-1, 1, batch_y.shape[2], batch_y.shape[3]))
            predicted_latent_vectors = main_model(batch_meteo, batch_source)
            target_latent_vectors = target_mu.view(batch_y.size(0), batch_y.size(1), latent_dim)
            loss = F.mse_loss(predicted_latent_vectors, target_latent_vectors)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            progress_bar.set_postfix(Loss=f"{loss.item():.6f}")

        avg_train_loss = running_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        main_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for val_meteo, val_source, val_y in val_loader:
                val_meteo, val_source, val_y = val_meteo.to(device), val_source.to(device), val_y.to(device)
                target_mu_val, _ = vae_model.encoder(val_y.view(-1, 1, val_y.shape[2], val_y.shape[3]))
                predicted_latent_val = main_model(val_meteo, val_source)
                target_latent_val = target_mu_val.view(val_y.size(0), val_y.size(1), latent_dim)
                val_loss += F.mse_loss(predicted_latent_val, target_latent_val).item()

        avg_val_loss = val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)
        print(f"Main Model Epoch {epoch}: Train Loss={avg_train_loss:.6f}, Val Loss={avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(main_model.state_dict(), 'best_main_model.pth')
            print(f"✓ 已保存最佳主模型权重 (Val Loss: {best_val_loss:.6f})")

    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Train Latent MSE Loss')
    plt.plot(history['val_loss'], label='Validation Latent MSE Loss')
    plt.title('Main Model Training & Validation Loss');
    plt.xlabel('Epoch');
    plt.ylabel('Loss')
    plt.legend();
    plt.grid(True);
    plt.savefig("main_model_loss_curves.png");
    plt.show()
    return main_model


# ===================================================================
#
#                 SECTION 7: MAIN EXECUTION BLOCK
#
# ===================================================================

if __name__ == "__main__":
    # --- 1（纯CNN提取）. 配置参数 ---
    torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root_path = r'C:\Users\31482\Desktop\experiment1-data\小块\分块100_10m'
    meteo_file = r'C:\Users\31482\Desktop\气象数据.xlsx'

    n_cases = 200
    batch_size = 4
    validation_split = 0.2
    n_timesteps = 60
    latent_dim = 64

    VAE_EPOCHS = 200
    MAIN_MODEL_EPOCHS = 100
    KL_ANNEALING_EPOCHS = 50

    print(f"设备: {device}, VAE周期: {VAE_EPOCHS}, 主模型周期: {MAIN_MODEL_EPOCHS}")

    # --- 2. 加载和准备数据 ---
    all_cases_data = load_all_cases(root_path, meteo_file, n_cases, n_timesteps)
    X_meteo_np, X_source_np, y_np = prepare_train_data(all_cases_data)

    meteo_scaler = StandardScaler();
    source_scaler = StandardScaler();
    y_scaler = MinMaxScaler(feature_range=(0, 1))

    X_meteo_scaled = meteo_scaler.fit_transform(X_meteo_np.reshape(-1, 2)).reshape(X_meteo_np.shape)
    X_source_scaled = source_scaler.fit_transform(X_source_np.reshape(-1, 4)).reshape(X_source_np.shape)
    y_scaled = y_scaler.fit_transform(y_np.reshape(-1, 1)).reshape(y_np.shape)

    X_meteo_tensor = torch.tensor(X_meteo_scaled, dtype=torch.float32)
    X_source_tensor = torch.tensor(X_source_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

    # --- 步骤 1（纯CNN提取）: 训练一个高性能的 VAE ---
    vae_model = VAE(latent_dim=latent_dim).to(device)
    train_vae(
        vae_model, y_tensor, VAE_EPOCHS, batch_size, n_timesteps, device, KL_ANNEALING_EPOCHS
    )
    vae_model.eval()

    print("\n✓✓✓ 高性能 VAE 训练阶段完成，现在开始训练主预测模型。✓✓✓\n")

    # --- 步骤 2: 为主模型训练准备数据拆分 ---
    X_meteo_train, X_meteo_val, X_source_train, X_source_val, y_train, y_val = train_test_split(
        X_meteo_tensor, X_source_tensor, y_tensor, test_size=validation_split, random_state=42)

    train_dataset = CustomDataset(X_meteo_train, X_source_train, y_train)
    val_dataset = CustomDataset(X_meteo_val, X_source_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # --- 步骤 3: 训练主预测模型 ---
    main_model = LatentSpacePredictionModel(latent_dim=latent_dim, seq_len=n_timesteps).to(device)
    main_optimizer = optim.Adam(main_model.parameters(), lr=1e-3)

    train_main_model(
        main_model, vae_model, train_loader, val_loader, MAIN_MODEL_EPOCHS, device, main_optimizer, latent_dim
    )

    # --- 步骤 4: 最终保存 ---
    best_model_weights = torch.load('best_main_model.pth')
    main_model.load_state_dict(best_model_weights)

    torch.save({
        'model_state_dict': main_model.state_dict(),
        'scalers': (meteo_scaler, source_scaler, y_scaler),
        'latent_dim': latent_dim
    }, 'main_model_full.pth')
    print("✓ 已保存 main_model_full.pth（包含最佳主模型和标准化器）")

    print("\n所有训练过程结束。")