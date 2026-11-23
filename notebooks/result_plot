import pandas as pd
import matplotlib.pyplot as plt

df_train = pd.read_csv("TRAIN_LOSS_2.csv")
df_val = pd.read_csv("VAL_LOSS_2.csv")

fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

# 
axs[0].plot(df_train['Step'], df_train['Value'], color='coral', linewidth=2, label='Train Loss')
axs[0].set_title("Tanítási Veszteség (Train Loss)", fontsize=13, fontweight="bold")
axs[0].set_xlabel("Epoch (Step)", fontsize=11)
axs[0].set_ylabel("Loss (Value)", fontsize=11)
axs[0].grid(True, linestyle=":", alpha=0.7)
axs[0].legend(loc="upper right")

# 
axs[1].plot(df_val['Step'], df_val['Value'], color='royalblue', linewidth=2, label='Validation Loss')
axs[1].set_title("Validációs Veszteség (Validation Loss)", fontsize=13, fontweight="bold")
axs[1].set_xlabel("Epoch (Step)", fontsize=11)
axs[1].set_ylabel("Loss (Value)", fontsize=11)
axs[1].grid(True, linestyle=":", alpha=0.7)
axs[1].legend(loc="upper right")

plt.tight_layout()
plt.show()