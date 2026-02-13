from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass
class BuildConfig:
    rna_train_csv: str
    rna_val_csv: str
    rna_test_csv: str
    signatures_csv: str
    checkpoint_path: str
    slide_features_path: str
    stage_trainval_csv: str
    output_dir: str
    output_prefix: str
    output_rna_prefix: str
    fold_start: int = 1
    fold_end: int = 5


def series_intersection(a: Iterable[str], b: Iterable[str]) -> List[str]:
    return sorted(list(set(a) & set(b)))


def setup_pathway_signatures(rna_df: pd.DataFrame, signatures_csv: str) -> Tuple[List[List[str]], List[int]]:
    signatures = pd.read_csv(signatures_csv)
    omic_names: List[List[str]] = []

    for col in signatures.columns:
        genes = signatures[col].dropna().unique().tolist()
        overlapped = series_intersection(genes, rna_df.columns)
        omic_names.append(overlapped)

    omic_sizes = [len(omic) for omic in omic_names]
    return omic_names, omic_sizes


def get_signatures_rna(
    rna_data: pd.DataFrame,
    case_id: str,
    omic_names: Sequence[Sequence[str]],
) -> Tuple[List[np.ndarray], List[torch.Tensor]]:
    rna_values: List[np.ndarray] = []
    rna_values_tensor: List[torch.Tensor] = []

    for omic_name in omic_names:
        row = rna_data[rna_data["CaseID"] == case_id][list(omic_name)]
        row_values = row.values.flatten()
        rna_values.append(row_values)
        rna_values_tensor.append(torch.tensor(row_values, dtype=torch.float32))

    return rna_values, rna_values_tensor


def snn_block(dim1: int, dim2: int, dropout: float = 0.25) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim1, dim2),
        nn.ELU(),
        nn.AlphaDropout(p=dropout, inplace=False),
    )


class Adaptor(nn.Module):
    def __init__(self, omic_sizes: Sequence[int]) -> None:
        super().__init__()
        hidden = [768, 768]
        sig_networks = []

        for input_dim in omic_sizes:
            fc_omic = [snn_block(dim1=input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(snn_block(dim1=hidden[i], dim2=hidden[i + 1], dropout=0.25))
            sig_networks.append(nn.Sequential(*fc_omic))

        self.sig_networks = nn.ModuleList(sig_networks)

    def forward(self, x_omic: Sequence[torch.Tensor]) -> torch.Tensor:
        h_omic = [self.sig_networks[idx](sig_feat.float()) for idx, sig_feat in enumerate(x_omic)]
        x = torch.mean(torch.stack(h_omic, dim=0), dim=0)
        return x


def to_numpy_1d(feature: object) -> np.ndarray:
    if isinstance(feature, torch.Tensor):
        arr = feature.detach().cpu().numpy()
    else:
        arr = np.asarray(feature)
    return arr.reshape(-1)


def build_case_index(rna_df: pd.DataFrame) -> set:
    return set(rna_df["CaseID"].values.tolist())


def load_rna_tables(config: BuildConfig) -> Dict[str, pd.DataFrame]:
    return {
        "train": pd.read_csv(config.rna_train_csv),
        "val": pd.read_csv(config.rna_val_csv),
        "test": pd.read_csv(config.rna_test_csv),
    }


def collect_fold_features(
    fold: int,
    slide_data: Dict[str, object],
    rna_tables: Dict[str, pd.DataFrame],
    omic_names: Sequence[Sequence[str]],
    omic_sizes: Sequence[int],
    adaptor: Adaptor,
    stage_trainval_csv: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[np.ndarray]], Dict[str, np.ndarray], List[str]]:
    stage_data = pd.read_csv(stage_trainval_csv)
    stage_data = stage_data[stage_data["fold"] != fold]
    allowed_slides = set(stage_data["slide_id"].values.tolist())

    train_cases = build_case_index(rna_tables["train"])
    val_cases = build_case_index(rna_tables["val"])
    test_cases = build_case_index(rna_tables["test"])

    wsi_features: Dict[str, np.ndarray] = {}
    rna_features: Dict[str, List[np.ndarray]] = {}
    fused_features: Dict[str, np.ndarray] = {}
    slide_wo_rna: List[str] = []

    adaptor.eval()
    with torch.no_grad():
        for slide_id, slide_feat in slide_data.items():
            case_id = slide_id[:12]
            if slide_id not in allowed_slides:
                continue

            if case_id in train_cases:
                rna_values, rna_tensors = get_signatures_rna(rna_tables["train"], case_id, omic_names)
            elif case_id in val_cases:
                rna_values, rna_tensors = get_signatures_rna(rna_tables["val"], case_id, omic_names)
            elif case_id in test_cases:
                rna_values, rna_tensors = get_signatures_rna(rna_tables["test"], case_id, omic_names)
            else:
                slide_wo_rna.append(slide_id)
                continue

            rna_embed = adaptor(rna_tensors).detach().cpu().numpy().reshape(-1)
            wsi_arr = to_numpy_1d(slide_feat)

            wsi_features[slide_id] = wsi_arr
            rna_features[slide_id] = rna_values
            fused_features[slide_id] = np.concatenate((rna_embed, wsi_arr), axis=0)

    return wsi_features, rna_features, fused_features, slide_wo_rna


def save_fold_outputs(
    fold: int,
    output_dir: str,
    output_prefix: str,
    output_rna_prefix: str,
    omic_sizes: Sequence[int],
    wsi_features: Dict[str, np.ndarray],
    rna_features: Dict[str, List[np.ndarray]],
    fused_features: Dict[str, np.ndarray],
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    torch.save(
        {
            "WSI_features": wsi_features,
            "omic_sizes": list(omic_sizes),
            "WSI_RNA_features": fused_features,
        },
        os.path.join(output_dir, f"{output_prefix}_fold{fold}.pth"),
    )

    torch.save(
        {
            "RNA_features": rna_features,
            "omic_sizes": list(omic_sizes),
        },
        os.path.join(output_dir, f"{output_rna_prefix}_fold{fold}.pth"),
    )


def parse_args() -> BuildConfig:
    parser = argparse.ArgumentParser(description="Construct multimodal (WSI + RNA) graph features.")
    parser.add_argument(
        "--rna-train-csv",
        default="./tcga_pan_rna_seq/exp_data_log_trans/tcga_pan_train_processedr_fpkm_uq_unstranded_log_transformed.csv",
    )
    parser.add_argument(
        "--rna-val-csv",
        default="./tcga_pan_rna_seq/exp_data_log_trans/tcga_pan_val_processedr_fpkm_uq_unstranded_log_transformed.csv",
    )
    parser.add_argument(
        "--rna-test-csv",
        default="./tcga_pan_rna_seq/exp_data_log_trans/tcga_pan_test_processedr_fpkm_uq_unstranded_log_transformed.csv",
    )
    parser.add_argument(
        "--signatures-csv",
        default="./datasets_csv/metadata/hallmarks_signatures.csv",
    )
    parser.add_argument("--checkpoint-path", default="./rna_adaptor/870_checkpoint.pth.tar")
    parser.add_argument(
        "--slide-features-path",
        default="../gigapath_slide_encoder/features/tcga_pa_cancer_gigafeatures.pth",
    )
    parser.add_argument(
        "--stage-trainval-csv",
        default="./datasets_csv/tcga_brca_her2/TCGA_BRCA_HER2_DU_trainval.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="./2omic_features_graph_data/fpkm_uq_unstranded_log_transformed/tcga_her2_5cv",
    )
    parser.add_argument(
        "--output-prefix",
        default="fusedGCL_tcga_her2_trainval_w_snnrna_features",
    )
    parser.add_argument(
        "--output-rna-prefix",
        default="fusedGCL_tcga_her2trainval_hallmarkrna_features",
    )
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=5)

    args = parser.parse_args()
    return BuildConfig(
        rna_train_csv=args.rna_train_csv,
        rna_val_csv=args.rna_val_csv,
        rna_test_csv=args.rna_test_csv,
        signatures_csv=args.signatures_csv,
        checkpoint_path=args.checkpoint_path,
        slide_features_path=args.slide_features_path,
        stage_trainval_csv=args.stage_trainval_csv,
        output_dir=args.output_dir,
        output_prefix=args.output_prefix,
        output_rna_prefix=args.output_rna_prefix,
        fold_start=args.fold_start,
        fold_end=args.fold_end,
    )


def validate_paths(config: BuildConfig) -> None:
    required = [
        config.rna_train_csv,
        config.rna_val_csv,
        config.rna_test_csv,
        config.signatures_csv,
        config.checkpoint_path,
        config.slide_features_path,
        config.stage_trainval_csv,
    ]
    missing = [p for p in required if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def main() -> None:
    config = parse_args()
    validate_paths(config)

    rna_tables = load_rna_tables(config)
    omic_names, omic_sizes = setup_pathway_signatures(rna_tables["test"], config.signatures_csv)

    print("omic_sizes:", omic_sizes)
    print("sum(omic_sizes):", int(np.sum(np.asarray(omic_sizes))))
    print("num_pathways:", len(omic_sizes))

    adaptor = Adaptor(omic_sizes)
    checkpoint = torch.load(config.checkpoint_path, map_location=torch.device("cpu"))
    msg = adaptor.load_state_dict(checkpoint["omic_adaptor"])
    print("missing_keys:", msg.missing_keys)

    slide_data = torch.load(config.slide_features_path)
    if not isinstance(slide_data, dict):
        raise TypeError(f"Expected slide features to be a dict, got {type(slide_data)}")

    for fold in range(config.fold_start, config.fold_end + 1):
        wsi_features, rna_features, fused_features, slide_wo_rna = collect_fold_features(
            fold=fold,
            slide_data=slide_data,
            rna_tables=rna_tables,
            omic_names=omic_names,
            omic_sizes=omic_sizes,
            adaptor=adaptor,
            stage_trainval_csv=config.stage_trainval_csv,
        )

        print(f"fold={fold} | WSI_features: {len(wsi_features)}")
        print(f"fold={fold} | RNA_features: {len(rna_features)}")
        print(f"fold={fold} | WSI_RNA_features: {len(fused_features)}")
        if slide_wo_rna:
            print(f"fold={fold} | slides without RNA: {len(slide_wo_rna)}")

        save_fold_outputs(
            fold=fold,
            output_dir=config.output_dir,
            output_prefix=config.output_prefix,
            output_rna_prefix=config.output_rna_prefix,
            omic_sizes=omic_sizes,
            wsi_features=wsi_features,
            rna_features=rna_features,
            fused_features=fused_features,
        )


if __name__ == "__main__":
    main()
