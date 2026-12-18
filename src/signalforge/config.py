"""Load settings from configs/*.yaml into typed objects."""

from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]


class DatasetConfig(BaseModel):
    sample_url: str
    sample_truth_url: str  # hand-labelled templates for the 2,000-line sample
    full_url: str
    log_file: str


class QualityConfig(BaseModel):
    max_parse_failure_rate: float


class TemplateConfig(BaseModel):
    sim_th: float
    depth: int


class Settings(BaseModel):
    data_dir: Path
    quality: QualityConfig
    datasets: dict[str, DatasetConfig]
    templates: dict[str, TemplateConfig]

    def raw_dir(self, dataset: str) -> Path:
        return ROOT / self.data_dir / "raw" / dataset

    def bronze_dir(self) -> Path:
        return ROOT / self.data_dir / "bronze"

    def silver_dir(self) -> Path:
        return ROOT / self.data_dir / "silver"


def load_settings(path: Path | None = None) -> Settings:
    path = path or ROOT / "configs" / "datasets.yaml"
    return Settings(**yaml.safe_load(path.read_text()))
