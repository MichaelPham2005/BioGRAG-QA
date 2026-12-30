from __future__ import annotations

from src.dataset.expla_graphs import ExplaGraphsDataset
from src.dataset.medqa_usmle import MedQAUSMLEDataset
from src.dataset.medqa_umls import MedQAUMLSDataset

load_dataset = {
    'expla_graphs': ExplaGraphsDataset,
    'medqa_usmle': MedQAUSMLEDataset,
    'medqa_umls': MedQAUMLSDataset,
}

try:
    from src.dataset.webqsp import WebQSPDataset
    load_dataset['webqsp'] = WebQSPDataset
except ImportError:
    pass
