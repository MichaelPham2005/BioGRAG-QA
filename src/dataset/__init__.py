from src.dataset.expla_graphs import ExplaGraphsDataset
from src.dataset.webqsp import WebQSPDataset
from src.dataset.medqa_usmle import MedQAUSMLEDataset

load_dataset = {
    'expla_graphs': ExplaGraphsDataset,
    'webqsp': WebQSPDataset,
    'medqa_usmle': MedQAUSMLEDataset,
}
