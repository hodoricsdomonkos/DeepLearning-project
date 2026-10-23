from pathlib import Path
import numpy as np
import torch
import pandas as pd
import json
import torch.utils.data as data
import matplotlib.pyplot as plt
import torch.nn.functional as F
import random

class SignalDataset(data.Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.data_files = list(Path(data_dir).rglob('*.csv')) 

        self.left_lanes = [f for f in self.data_files if 'left' in str(f)]
        self.right_lanes = [f for f in self.data_files if 'right' in str(f)]  
        
    def __len__(self):
        return len(self.left_lanes)

    def __getitem__(self, idx):
        left_csv_path = self.left_lanes[idx]
        left_json_path = left_csv_path.with_suffix('.json')
        
        # bal és egy véletlenszerű jobb kiválasztása
        df_left = pd.read_csv(left_csv_path)
        with open(left_json_path, 'r', encoding = 'utf8',) as f:
            json_left = json.load(f)

        t_start, t_end = self._get_vehicle_time_window(json_left)

        cut_mask = (df_left['t'] >= t_start) & (df_left['t'] <= t_end)
        df_left_cutted = df_left[cut_mask].reset_index(drop = True)

        left_1, left_2 = self.sum_by_lanes(df_left_cutted)# left / right jelzi, hogy melyik sávban haladt autó, _sum1 = sumT1_T8, _sum2 = sumT9_T16
        L = len(df_left_cutted)

        # véletlenszerű jobb oldali jel hozzáadása
        right_csv_path = random.choice(self.right_lanes)
        df_right = pd.read_csv(right_csv_path)

        right_full_1, right_full_2 = self.sum_by_lanes(df_right)
        len_right = len(right_full_1)

        if len_right >= L:
            start_idx = np.random.randint(0, len_right - L + 1)
            right_1 = right_full_1[start_idx : start_idx + L]
            right_2 = right_full_2[start_idx : start_idx + L] 
        else:
            pad_amount = L - len_right
            right_1 = np.pad(right_full_1,(0,pad_amount),mode='constant', constant_values=0.0)
            right_2 = np.pad(right_full_2,(0,pad_amount),mode='constant', constant_values=0.0)

        combined_1 = left_1 + right_1
        combined_2 = left_2 + right_2 

        norm_comb_1, norm_comb_2, norm_left_1, norm_left_2, norm_right_1, norm_right_2 = self._normalize(combined_1, combined_2, left_1, left_2, right_1, right_2)

        # Bemenet (X): 2 csatorna [összegzett Lane 1, összegzett Lane 2] (2,L)
        x = np.stack([norm_comb_1, norm_comb_2], axis=0)

        # Kimenet (y): 4 csatorna [bal Lane 1, bal Lane 2, jobb Lane 1, jobb Lane 2] (4,L)
        y = np.stack([norm_left_1, norm_left_2, norm_right_1, norm_right_2], axis=0)

        x_tensor = torch.from_numpy(x).float()
        y_tensor = torch.from_numpy(y).float()

        # relatív időtengely 
        t_arr = (df_left_cutted['t'] - df_left_cutted['t'].iloc[0]).to_numpy()

        return x_tensor, y_tensor, t_arr
    
# ===================================================== NORMALIZE ==============================================
    def _normalize(self, c1, c2, ls1, ls2, rs1, rs2): # symmetric min - max normalization: 2*((x-min(x))/(max(x)-min(x)))-1
        c1_zero_mean = c1 - c1.mean()
        c2_zero_mean = c2 - c2.mean()

        ls1_zero_mean = ls1 - ls1.mean()
        ls2_zero_mean = ls2 - ls2.mean()

        rs1_zero_mean = rs1 - rs1.mean()
        rs2_zero_mean = rs2 - rs2.mean()

        max_val= max(abs(c1_zero_mean).max(), abs(c2_zero_mean).max(),
                     abs(ls1_zero_mean).max(), abs(ls2_zero_mean).max(),
                    abs(rs1_zero_mean).max(), abs(rs2_zero_mean).max())

        scale = max_val if max_val > 0 else 1

        norm_comb_1 = c1_zero_mean / scale
        norm_comb_2 = c2_zero_mean / scale

        norm_left_1 = ls1_zero_mean / scale
        norm_left_2 = ls2_zero_mean / scale
        norm_right_1 = rs1_zero_mean / scale
        norm_right_2 = rs2_zero_mean / scale

        return norm_comb_1, norm_comb_2, norm_left_1, norm_left_2, norm_right_1, norm_right_2
# ==================================================================================================================

# ========================================== SUM OF SIGNALS OF THE GAUGES ==========================================
    def sum_by_lanes(self, df):
        sum_T1_T8 = np.zeros(len(df), dtype=np.float32)
        sum_T9_T16 = np.zeros(len(df), dtype=np.float32)

        for i in range(1, 9):
                s=f'T{i}'
                if s in df.columns:
                    sum_T1_T8 += df[s].to_numpy()
            
        for i in range(9, 17):
                s=f'T{i}'
                if s in df.columns:
                    sum_T9_T16 += df[s].to_numpy()
            
        return sum_T1_T8, sum_T9_T16
# ===================================================================================================

# ==================================== PICK A RANDOM VEHICLE IN THE MEASURE =========================
    def _get_vehicle_time_window(self, json_data, margin=0.1):
        vehicles = json_data.get('models', [])

        vehicle = np.random.choice(vehicles)
        axle_times =[]

        axle_times.extend(vehicle['main_line_axle_times'])
        axle_times.extend(vehicle['support_line_axle_times'])

        t_start = min(axle_times) - margin
        t_end = max(axle_times) + margin
        return t_start, t_end
# ===================================================================================================

# ======================================= PLOT ======================================================
    def plot_demixing(self, idx):
        x_tensor, y_tensor, t_arr = self[idx]
        x = x_tensor.numpy()
        y = y_tensor.numpy()
        TIME = t_arr

        fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=False, sharey=True)

        # Összegzett jelek
        axs[0].plot(TIME, x[0], label='Kombinált Lane 1 (T1–T8)', color='tab:blue', linewidth=1.5)
        axs[0].plot(TIME, x[1], label='Kombinált Lane 2 (T9–T16)', color='tab:red', linewidth=1.5)
        axs[0].set_title('Összegzett jelek', fontsize=11)
        axs[0].set_ylabel('Normalizált jel')
        axs[0].grid(True, alpha=0.3)
        axs[0].legend(loc='upper right')

        # autó bal sávban 
        axs[1].plot(TIME, y[0], label='autó bal sávban -> jobb sávos jel', color='tab:blue', linewidth=1.5)
        axs[1].plot(TIME, y[1], label='autó bal sávban -> bal sávos jel', color='tab:red', linewidth=1.5)
        axs[1].set_title('Bal sávban haladó jármű szeparált jelei', fontsize=11)
        axs[1].set_ylabel('Skálázott deformáció')
        axs[1].grid(True, alpha=0.3)
        axs[1].legend(loc='upper right')

        # autó jobb sávban
        axs[2].plot(TIME, y[2], label='autó jobb sávban -> jobb sávos jel', color='tab:blue', linewidth=1.5)
        axs[2].plot(TIME, y[3], label='autó jobb sávban -> bal sávos jel', color='tab:red', linewidth=1.5)
        axs[2].set_title('Jobb sávban haladó jármű szeparált jelei', fontsize=11)
        axs[2].set_xlabel(' Relatív idő [s]')
        axs[2].set_ylabel('Skálázott deformáció')
        axs[2].grid(True, alpha=0.3)
        axs[2].legend(loc='upper right')

        plt.tight_layout()
        plt.show()
        return fig, axs
# ===============================================================================================================

# =============================================== PADDING =======================================================
def pad_collate_fn(batch):
    xs, ys, _ = zip(*batch)

    max_len = max(x.shape[1] for x in xs)

    padded_xs = []
    padded_ys = []
    masks = []

    for x,y in zip(xs, ys):
        L = x.shape[1]
        pad_length = max_len - L 
        # padding a jel két szélére
        pad_left = pad_length // 2
        pad_right = pad_length - pad_left

        padded_x = F.pad(x, (pad_left,pad_right), mode = 'constant', value = 0.0)
        padded_y = F.pad(y, (pad_left, pad_right), mode = 'constant', value = 0.0)

        # maszk az áthaladási időablak megtartására
        mask = torch.zeros(max_len, dtype = torch.bool)
        mask[pad_left : pad_left + L] = True

        padded_xs.append(padded_x)
        padded_ys.append(padded_y)
        masks.append(mask)

    batch_x = torch.stack(padded_xs,dim=0)
    batch_y = torch.stack(padded_ys,dim=0)
    batch_mask = torch.stack(masks, dim=0)

    return batch_x, batch_y, batch_mask

def plot_padded_batch_sample(batch_x, batch_y, batch_mask, sample_idx=0):
    #
    x = batch_x[sample_idx].numpy()        # Alak: (2, L)
    y = batch_y[sample_idx].numpy()        # Alak: (4, L)
    mask = batch_mask[sample_idx].numpy()  # Alak: (L,)

    L = x.shape[1]
    sample_indices = np.arange(L)

    # 2. Érvényes jeltartomány határainak megkeresése
    valid_indices = np.where(mask)[0]
    start_valid = valid_indices[0] if len(valid_indices) > 0 else 0
    end_valid = valid_indices[-1] if len(valid_indices) > 0 else L - 1

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, sharey=True)

    # 1. Bemenet (Kombinált)
    axes[0].plot(sample_indices, x[0], label='Kombinált Lane 1 (T1–T8)', color='tab:blue')
    axes[0].plot(sample_indices, x[1], label='Kombinált Lane 2 (T9–T16)', color='tab:red')
    axes[0].set_title(f"Batch minta #{sample_idx} – Szuperponált bemenet (szimmetrikusan paddingelve)")
    axes[0].set_ylabel("Normalizált jel")
    axes[0].grid(True, alpha=0.3)

    # 2. Cél 1: Bal jármű
    axes[1].plot(sample_indices, y[0], label='autó bal sávban -> jobb sávos jel', color='tab:blue')
    axes[1].plot(sample_indices, y[1], label='autó bal sávban -> bal sávos jel', color='tab:red')
    axes[1].set_title("Bal sávban haladó jármű")
    axes[1].set_ylabel("Skálázott jel")
    axes[1].grid(True, alpha=0.3)

    # 3. Cél 2: Jobb jármű
    axes[2].plot(sample_indices, y[2], label='autó jobb sávban -> jobb sávos jel', color='tab:blue')
    axes[2].plot(sample_indices, y[3], label='autó jobb sávban -> bal sávos jel', color='tab:red')
    axes[2].set_title("Jobb sávban haladó jármű")
    axes[2].set_ylabel("Skálázott jel")
    axes[2].grid(True, alpha=0.3)

    # 4. maszk
    axes[3].step(sample_indices, mask.astype(int), label='Maszk (1 = Valós adat, 0 = Padding)', color='black', where='mid')
    axes[3].set_title("Maszk")
    axes[3].set_ylabel("Maszk")
    axes[3].set_xlabel("Diszkrét minta / Időlépés index")
    axes[3].grid(True, alpha=0.3)

    # Padding területek vizuális megjelölése (szürke kitöltés) a felső 3 ábrán
    for i in range(3):
        if start_valid > 0:
            axes[i].axvspan(0, start_valid, color='gray', alpha=0.2, label='Padding' if i == 0 else None)
        if end_valid < L - 1:
            axes[i].axvspan(end_valid, L - 1, color='gray', alpha=0.2)
        axes[i].legend(loc="upper right")

    axes[3].legend(loc="upper right")
    plt.tight_layout()
    plt.show()
# ================================================================================================================

if __name__ == '__main__':
    dataset = SignalDataset('./data')
    
    loader = data.DataLoader(dataset, batch_size=16, shuffle= True, collate_fn = pad_collate_fn)
    batch_x, batch_y, batch_mask = next(iter(loader))
    print(batch_x.shape)
    print(batch_y.shape)
    print(batch_mask.shape)

    #plot_padded_batch_sample(batch_x, batch_y, batch_mask)
    dataset.plot_demixing(12)