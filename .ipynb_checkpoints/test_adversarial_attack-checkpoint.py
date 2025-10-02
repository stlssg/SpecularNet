import torch
import numpy as np
import pytorch_lightning as pl
from sklearn.metrics import classification_report
import glob
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from model import DomTreeAutoencoderWithDomain, DomTreeAutoencoderWithoutDomain

class GraphDataset(Dataset):
    def __init__(self, npz_file, with_domain=True):
        self.npz_file = npz_file
        self.with_domain = with_domain

    def __len__(self):
        return len(self.npz_file)

    def __getitem__(self, idx):
        graph = np.load(self.npz_file[idx])

        node_feature = torch.from_numpy(graph['node_feature'][:, 2:]).float()
        edge_index = torch.from_numpy(graph['edge_index']).long()
        label = torch.from_numpy(graph['label']).float()
        if self.with_domain:
            domain = torch.from_numpy(graph['domain']).float()
            len_domain = torch.from_numpy(graph['len_domain']).long()
            data = Data(x=node_feature, edge_index=edge_index, y=label, domain=domain, len_domain=len_domain)  
        else:
            data = Data(x=node_feature, edge_index=edge_index, y=label)     
            
        return data
    
class GraphDataModule(pl.LightningDataModule):
    def __init__(self, dataset_test, with_domain=True, batch_size=16):
        super().__init__()
        self.dataset_test = dataset_test
        self.batch_size = batch_size
        self.with_domain = with_domain
        
    def setup(self, stage=None):
        self.test_dataset = GraphDataset(self.dataset_test, self.with_domain)

    def predict_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=8, pin_memory=True, persistent_workers=True)
    
def generate_peformance(results, threshold, beta=1., description=None):
    def confidence(e, threshold=threshold, beta=beta):
        return 1 / (1 + np.exp(beta * (e - threshold)))
    
    errors = np.concatenate([r[0] for r in results])
    trues = 1-np.concatenate([t[1] for t in results])    
    prob_pred_error = np.concatenate([t[2] for t in results])
    
    prob_pred_threshold = [confidence(error) for error in errors]
    preds = [prob/2 + prob_pred_threshold[i]/2 for i, prob in enumerate(prob_pred_error)]
    preds = 1 - np.round(preds)
    
    if description:
        print(description)
    print(classification_report(trues, preds, digits=4))
    
g_1_no_deltaphish = glob.glob('data/SpacePhish/dataset/deltaphish/no_attack/*.npz')
g_1_sa_deltaphish = glob.glob('data/SpacePhish/dataset/deltaphish/simple_attack/*.npz')
g_1_aa_deltaphish = glob.glob('data/SpacePhish/dataset/deltaphish/advanced_attack/*.npz')

g_1_no_zenodo = glob.glob('data/SpacePhish/dataset/zenodo/no_attack/*.npz')
g_1_sa_zenodo = glob.glob('data/SpacePhish/dataset/zenodo/simple_attack/*.npz')
g_1_aa_1_zenodo = glob.glob('data/SpacePhish/dataset/zenodo/advanced_attack_1/*.npz')
g_1_aa_2_zenodo = glob.glob('data/SpacePhish/dataset/zenodo/advanced_attack_2/*.npz')

base_feat_size = 32
hidden_channel = 64
topk_ratio = 0.2
batch_size = 8
learning_rate = 1e-3
optimizer_para = None

model_with_domain = DomTreeAutoencoderWithDomain.load_from_checkpoint(
    'data/pretrained_model/SpecularNet_with_domain.ckpt', # or with your own model
    base_feat_size = base_feat_size,
    hidden_channel = hidden_channel,
    optimizer_para = optimizer_para,
    topk_ratio = topk_ratio,
    batch_size = batch_size,
    learning_rate = learning_rate
)

trainer = pl.Trainer(
    max_epochs = 20,
    devices = "auto", 
    accelerator = "auto",
    enable_progress_bar = True,
    num_sanity_val_steps = 0
)

threshold_1 = 0.6077955268297938

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_no_deltaphish))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on deltaphish without attack')

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_sa_deltaphish))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on deltaphish with simple attack')

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_aa_deltaphish))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on deltaphish with advanced attack')

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_no_zenodo))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on zenodo without attack')

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_sa_zenodo))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on zenodo with simple attack')

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_aa_1_zenodo))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on zenodo with advanced attack 1')

model_with_domain.eval()
with torch.inference_mode():
    results = trainer.predict(model_with_domain, GraphDataModule(g_1_aa_2_zenodo))
generate_peformance(results, threshold_1, 1., 'Performance of adversarial attack on zenodo with advanced attack 2')