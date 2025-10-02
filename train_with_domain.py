import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning import seed_everything
import time
import glob
from torch.multiprocessing import set_start_method
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from model import DomTreeAutoencoderWithDomain as DomTreeAutoencoder

set_start_method('fork')
seed = 2025
seed_everything(seed, workers=True)
torch.set_printoptions(precision=16)
torch.multiprocessing.set_sharing_strategy('file_system')

g_0_phishpedia = glob.glob('data/Phishpedia/dataset_with_domain/benign/*.npz')
g_0_phishpedia.sort()
g_1_phishpedia = glob.glob('data/Phishpedia/dataset_with_domain/phish/*.npz')
g_1_phishpedia.sort()

y = [0 for _ in range(len(g_0_phishpedia))] + [1 for _ in range(len(g_1_phishpedia))]
X_train, X_val, _, _ = train_test_split(
    g_0_phishpedia + g_1_phishpedia, y, 
    test_size = 0.2, 
    random_state = seed, 
    stratify = y
)

class GraphDataset(Dataset):
    def __init__(self, npz_file):
        self.npz_file = npz_file

    def __len__(self):
        return len(self.npz_file)

    def __getitem__(self, idx):
        graph = np.load(self.npz_file[idx])
        
        node_feature = torch.from_numpy(graph['node_feature'][:, 2:]).float()
        edge_index = torch.from_numpy(graph['edge_index']).long()
        label = torch.from_numpy(graph['label']).float()
        domain = torch.from_numpy(graph['domain']).float()
        len_domain = torch.from_numpy(graph['len_domain']).long()
        
        data = Data(
            x = node_feature, 
            edge_index = edge_index, 
            y = label, 
            domain = domain, 
            len_domain = len_domain
        )        
        
        return data
    
class GraphDataModule(pl.LightningDataModule):
    def __init__(self, dataset_train, dataset_val, dataset_test, batch_size=16):
        super().__init__()
        self.dataset_train = dataset_train
        self.dataset_val = dataset_val
        self.dataset_test = dataset_test
        self.batch_size = batch_size

    def setup(self, stage=None):
        self.train_dataset = GraphDataset(self.dataset_train)
        self.val_dataset = GraphDataset(self.dataset_val)
        self.test_dataset = GraphDataset(self.dataset_test)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=8, pin_memory=True, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=8, pin_memory=True, persistent_workers=True)

    def predict_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=8, pin_memory=True, persistent_workers=True)
    

experiment_name = f"SpecularNet_with_domain_{str(time.time() * 1000000).split('.')[0]}"

base_feat_size = 32
hidden_channel = 64
topk_ratio = 0.2
batch_size = 8
learning_rate = 1e-3
optimizer_para = (len(X_train) // batch_size) + 1
device = 'cuda' if torch.cuda.is_available() else 'cpu'

early_stop_callback = EarlyStopping(monitor="val_epoch_loss", min_delta=0.00, patience=3, verbose=False, mode="min")
checkpoint_callback = ModelCheckpoint(dirpath=f'checkpoints/{experiment_name}/', save_top_k=2, monitor="val_epoch_loss")

data_module = GraphDataModule(X_train, X_val, X_val, batch_size) # the test (val) is needed here to derive the threshold
model = DomTreeAutoencoder(
    base_feat_size = base_feat_size,
    hidden_channel = hidden_channel,
    optimizer_para = optimizer_para,
    topk_ratio = topk_ratio,
    batch_size = batch_size,
    learning_rate = learning_rate
).to(device)

trainer = pl.Trainer(
    max_epochs = 20,
    devices = "auto", 
    accelerator = "auto",
    enable_progress_bar = True,
    num_sanity_val_steps = 0,
    callbacks=[early_stop_callback, checkpoint_callback]
)

trainer.fit(model=model, datamodule=data_module)

best_model = DomTreeAutoencoder.load_from_checkpoint(
    checkpoint_callback.best_model_path, 
    base_feat_size = base_feat_size,
    hidden_channel = hidden_channel,
    optimizer_para = optimizer_para,
    topk_ratio = topk_ratio,
    batch_size = batch_size,
    learning_rate = learning_rate
).to(device)
print('The best model has been saved in:', checkpoint_callback.best_model_path)

best_model.eval()
with torch.inference_mode():
    results_val = trainer.predict(best_model, data_module)

    errors = np.concatenate([r[0] for r in results_val])
    trues = np.concatenate([r[1] for r in results_val])

    len_0_test, len_1_test = int(len(g_0_phishpedia) * 0.1)+1, int(len(g_1_phishpedia) * 0.1)+1
    ratio = len_0_test / (len_0_test+len_1_test)
    threshold = np.quantile(errors, ratio)
    print('The threshold is:', threshold)