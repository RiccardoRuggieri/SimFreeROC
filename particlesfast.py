import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm

# ==========================================
# 1. MODELS
# ==========================================
class DeepSetVectorField(nn.Module):
    def __init__(self, spatial_dim=2, hidden_dim=64):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(spatial_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )

        self.psi = nn.Sequential(
            nn.Linear(1 + spatial_dim + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, spatial_dim)
        )

    def forward(self, t, x):
        B, m, d = x.shape
        features = self.phi(x)
        mu_embedding = features.mean(dim=1)
        mu_expanded = mu_embedding.unsqueeze(1).expand(B, m, -1)

        if not isinstance(t, torch.Tensor):
            t = torch.tensor([t], dtype=torch.float32, device=x.device)

        t_expanded = t.view(1, 1, 1).expand(B, m, 1)
        psi_input = torch.cat([t_expanded, x, mu_expanded], dim=-1)
        return self.psi(psi_input)


class PreciseNeuralOperator(nn.Module):
    def __init__(self, spatial_dim=2, hidden_dim=256):
        super().__init__()
        
        self.branch = nn.Sequential(
            nn.Linear(6 * spatial_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.trunk = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, spatial_dim)
        )

    def forward(self, t, x0, v0, vt):
        B, m, d = x0.shape
        mu_x0 = x0.mean(dim=1, keepdim=True).expand(B, m, -1)
        mu_v0 = v0.mean(dim=1, keepdim=True).expand(B, m, -1)
        mu_vt = vt.mean(dim=1, keepdim=True).expand(B, m, -1)

        if not isinstance(t, torch.Tensor):
            t_tensor = torch.tensor([t], dtype=torch.float32, device=x0.device)
        else:
            t_tensor = t
            
        t_exp = t_tensor.view(1, 1, 1).expand(B, m, 1)
        
        t_encoded = torch.cat([t_exp, torch.sin(np.pi * t_exp), torch.cos(np.pi * t_exp)], dim=-1)

        branch_in = torch.cat([x0, v0, vt, mu_x0, mu_v0, mu_vt], dim=-1)
        b_out = self.branch(branch_in)
        t_out = self.trunk(t_encoded)
        
        combined = b_out * t_out
        return x0 + t_tensor.item() * self.decoder(combined)


# ==========================================
# 2. HIGH-PRECISION SOLVERS
# ==========================================
def rk4_step(vector_field, t, x, dt):
    k1 = vector_field(t, x)
    k2 = vector_field(t + dt/2, x + dt/2 * k1)
    k3 = vector_field(t + dt/2, x + dt/2 * k2)
    k4 = vector_field(t + dt, x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def rk4_simulate_full(vector_field, x0, t_eval):
    traj = [x0.clone()]
    x = x0
    for i in range(1, len(t_eval)):
        dt = t_eval[i] - t_eval[i-1]
        t = t_eval[i-1]
        x = rk4_step(vector_field, t, x, dt)
        traj.append(x.clone())
    return torch.stack(traj)


# ==========================================
# 3. LOSS & DATA & UTILS
# ==========================================
def compute_aggregation_loss(x_tk, x_T, T, alpha=2.0, beta=10.0, sigma=2.0):
    mu_tk = x_tk.mean(dim=1)
    bar_tk = mu_tk.mean(dim=0, keepdim=True)
    running_cost = -alpha * torch.exp(-((mu_tk - bar_tk)**2).sum(dim=-1) / sigma**2)

    mu_T = x_T.mean(dim=1)
    bar_T = mu_T.mean(dim=0, keepdim=True)
    terminal_cost = beta * ((mu_T - bar_T)**2).sum(dim=-1)

    return T * running_cost.mean() + terminal_cost.mean()

def generate_initial_data(B=50, m=100, d=2):
    centers = torch.randn(B, 1, d) * 10.0
    noise = torch.randn(B, m, d) * 2.5
    return centers + noise

def randomize_vector_field(vf):
    scale = torch.rand(1).item() * 0.2 + 0.05 
    for param in vf.parameters():
        nn.init.normal_(param, mean=0.0, std=scale)


# ==========================================
# 4. ROBUST OPERATOR TRAINING
# ==========================================
def get_or_train_operator(T=1.0, epochs=1000, filename="active_operator.pth"):
    operator = PreciseNeuralOperator()
    if os.path.exists(filename):
        print(f"Loading pre-trained Operator from {filename}...")
        operator.load_state_dict(torch.load(filename))
        return operator

    print("Executing BASELINE pre-training of the Neural Operator...")
    optimizer = optim.Adam(operator.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    t_eval = torch.linspace(0, T, steps=20)
    vf = DeepSetVectorField()

    for ep in range(epochs):
        if ep % 20 == 0: randomize_vector_field(vf)
        x0 = generate_initial_data(B=10, m=100) 
        
        with torch.no_grad():
            traj_true = rk4_simulate_full(vf, x0, t_eval)
            v0 = vf(0.0, x0)

        optimizer.zero_grad()
        loss = 0
        for i, t_val in enumerate(t_eval):
            if i == 0: continue 
            vt = vf(t_val, x0)
            x_pred = operator(t_val, x0, v0, vt)
            loss += nn.MSELoss()(x_pred, traj_true[i])
            
        loss = loss / (len(t_eval) - 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(operator.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        if ep % 100 == 0:
            print(f"Baseline Pretrain Epoch {ep:4d} | MSE Loss: {loss.item():.5f}")

    torch.save(operator.state_dict(), filename)
    print("Saved baseline Operator!")
    return operator


# ==========================================
# 5. VISUALIZATION 
# ==========================================
def calculate_plot_limits(data_initial, data_final, padding=2.0):
    all_data = torch.cat([data_initial, data_final], dim=0)
    min_x, max_x = all_data[:, :, 0].min().item(), all_data[:, :, 0].max().item()
    min_y, max_y = all_data[:, :, 1].min().item(), all_data[:, :, 1].max().item()
    max_range = max(max_x - min_x, max_y - min_y)
    mid_x, mid_y = (max_x + min_x) / 2, (max_y + min_y) / 2
    return (mid_x - max_range/2 - padding, mid_x + max_range/2 + padding,
            mid_y - max_range/2 - padding, mid_y + max_range/2 + padding)

def plot_populations(ax, data, title, limits):
    B = data.shape[0]
    colors = cm.get_cmap("tab10", B)
    centers = data.mean(dim=1).numpy()
    for i in range(B):
        pts = data[i].numpy()
        ax.scatter(pts[:, 0], pts[:, 1], s=15, color=colors(i), alpha=0.6)
        ax.scatter(centers[i, 0], centers[i, 1], marker='*', s=150, color=colors(i), edgecolors='black')
    ax.set_title(title); ax.set_xlim(limits[0], limits[1]); ax.set_ylim(limits[2], limits[3])
    ax.set_aspect('equal'); ax.grid(True, linestyle='--', alpha=0.7)

def plot_trajectories(traj, ax, limits, num_particles=20):
    traj = traj.numpy()
    T_steps, B, m, d = traj.shape
    colors = cm.get_cmap("tab10", B)
    for b in range(B):
        for i in range(min(num_particles, m)):
            ax.plot(traj[:, b, i, 0], traj[:, b, i, 1], alpha=0.3, color=colors(b))
    ax.set_title("Particle Trajectories"); ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3]); ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.7)

def plot_operator_vs_rk4(traj_rk4, traj_op, num_particles=15):
    traj_rk4 = traj_rk4.numpy()
    traj_op = traj_op.numpy()
    fig, ax = plt.subplots(figsize=(8, 8))
    b = 0  
    colors = cm.get_cmap("tab20", num_particles)
    for i in range(min(num_particles, traj_rk4.shape[2])):
        ax.plot(traj_rk4[:, b, i, 0], traj_rk4[:, b, i, 1], linestyle='-', color=colors(i), linewidth=2.5, alpha=0.7, label='RK4 (Ground Truth)' if i == 0 else "")
        ax.plot(traj_op[:, b, i, 0], traj_op[:, b, i, 1], linestyle='--', color=colors(i), linewidth=2.5, alpha=1.0, label='Neural Operator' if i == 0 else "")
        ax.scatter(traj_rk4[0, b, i, 0], traj_rk4[0, b, i, 1], color=colors(i), marker='o', s=40, zorder=5)
        ax.scatter(traj_op[-1, b, i, 0], traj_op[-1, b, i, 1], color=colors(i), marker='X', s=80, edgecolors='black', zorder=6)

    all_pts = np.concatenate([traj_rk4[:, b, :num_particles, :], traj_op[:, b, :num_particles, :]])
    min_x, max_x = all_pts[:, :, 0].min(), all_pts[:, :, 0].max()
    min_y, max_y = all_pts[:, :, 1].min(), all_pts[:, :, 1].max()
    max_range = max(max_x - min_x, max_y - min_y)
    mid_x, mid_y = (max_x + min_x) / 2, (max_y + min_y) / 2
    padding = 1.0
    ax.set_title("Neural Operator vs. RK4 Simulation")
    ax.set_xlim(mid_x - max_range/2 - padding, mid_x + max_range/2 + padding)
    ax.set_ylim(mid_y - max_range/2 - padding, mid_y + max_range/2 + padding)
    ax.set_aspect('equal'); ax.grid(True, linestyle='--', alpha=0.7); ax.legend()
    plt.tight_layout(); plt.show()


# ==========================================
# 6. MAIN EXPERIMENT (Active Learning Loop)
# ==========================================
def run_experiment():
    B_train = 10
    m_train = 100
    T = 1.0
    epochs = 2000

    model = DeepSetVectorField()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # I reduced the baseline pre-training to 1000 epochs because the active learning 
    # will do the heavy lifting from now on!
    operator = get_or_train_operator(T=T, epochs=1000, filename="active_operator.pth")
    
    # NEW: We need an optimizer for the Operator to fine-tune it online
    op_optimizer = optim.Adam(operator.parameters(), lr=2e-4)

    x0_val = generate_initial_data(B=5, m=259)
    x0_test = generate_initial_data(B=6, m=80)
    t_grid = torch.linspace(0.2, T - 0.2, steps=10) 

    print("\nStarting Active Learning Vector Field Training...")
    for epoch in range(epochs):
        
        # -----------------------------------------------------------
        # PHASE 1: Active Fine-Tuning of the Operator (Every 20 epochs)
        # -----------------------------------------------------------
        if epoch % 20 == 0:
            operator.train()
            model.eval() # Freeze VF
            for param in operator.parameters(): param.requires_grad = True
            
            # Generate RK4 Ground Truth for the CURRENT Vector Field
            x0_ft = generate_initial_data(B=8, m=100)
            t_ft = torch.linspace(0, T, steps=10)
            
            with torch.no_grad():
                traj_true = rk4_simulate_full(model, x0_ft, t_ft)
                v0_ft = model(0.0, x0_ft)
                
            # Quick 5-step gradient descent to correct any operator drift
            for _ in range(5):
                op_optimizer.zero_grad()
                loss_op = 0
                for i, t_val in enumerate(t_ft):
                    if i == 0: continue
                    with torch.no_grad():
                        vt_ft = model(t_val, x0_ft)
                    x_pred = operator(t_val, x0_ft, v0_ft, vt_ft)
                    loss_op += nn.MSELoss()(x_pred, traj_true[i])
                
                loss_op = loss_op / (len(t_ft) - 1)
                loss_op.backward()
                torch.nn.utils.clip_grad_norm_(operator.parameters(), max_norm=1.0)
                op_optimizer.step()

        # -----------------------------------------------------------
        # PHASE 2: Standard Vector Field Training
        # -----------------------------------------------------------
        operator.eval()
        for param in operator.parameters(): param.requires_grad = False
        model.train()
        optimizer.zero_grad()
        
        x0 = generate_initial_data(B_train, m_train)
        
        v0 = model(0.0, x0)
        vT = model(T, x0)
        x_T = operator(T, x0, v0, vT)
        
        total_loss = 0
        for t_k in t_grid:
            vtk = model(t_k.item(), x0)
            x_tk = operator(t_k.item(), x0, v0, vtk)
            total_loss += compute_aggregation_loss(x_tk, x_T, T) / len(t_grid)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                v0_val = model(0.0, x0_val)
                vT_val = model(T, x0_val)
                x_T_val = operator(T, x0_val, v0_val, vT_val)
                
                val_loss = 0
                for t_k in t_grid:
                    vtk_val = model(t_k.item(), x0_val)
                    x_tk_val = operator(t_k.item(), x0_val, v0_val, vtk_val)
                    val_loss += compute_aggregation_loss(x_tk_val, x_T_val, T) / len(t_grid)
                
            print(f"VF Epoch {epoch:4d} | Train Loss: {total_loss.item():.4f} | Fixed Val Loss: {val_loss.item():.4f} | Operator MSE: {loss_op.item():.5f}")

    print("Training done!")

    model.eval()
    with torch.no_grad():
        t_eval_test = torch.linspace(0, T, steps=20)
        traj_rk4 = rk4_simulate_full(model, x0_test, t_eval_test)
        
        v0_test = model(0.0, x0_test)
        traj_op_list = []
        for t_val in t_eval_test:
            vt_test = model(t_val.item(), x0_test)
            x_pred = operator(t_val.item(), x0_test, v0_test, vt_test)
            traj_op_list.append(x_pred)
        traj_op = torch.stack(traj_op_list)

    limits = calculate_plot_limits(traj_rk4[0], traj_rk4[-1])
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plot_populations(axes[0], traj_rk4[0], "Initial State ($t=0$)", limits)
    plot_populations(axes[1], traj_rk4[-1], "Final State ($t=T$)", limits)
    plot_trajectories(traj_rk4, axes[2], limits)
    plt.tight_layout()
    plt.show()

    plot_operator_vs_rk4(traj_rk4, traj_op)

if __name__ == "__main__":
    run_experiment()