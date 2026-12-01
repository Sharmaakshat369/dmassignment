
"""Forward-pass compatibility test for EASTKB on AIOps."""

import torch

from aiops_pipeline import load_aiops_dataset
from eas import EASConfig, EnhancedAnomalySimulation
from stfe import STFE, STFEConfig
from trkb import TrKBConfig, TripletKnowledgeBase


def main():
    print("=" * 60)
    print("EASTKB - AIOPS FORWARD-PASS TEST")
    print("=" * 60)

    # 1. Load AIOps dataset.
    dataset = load_aiops_dataset(window=16, stride=8)

    # Use a small batch of training windows.
    x_normal = torch.tensor(
        dataset.train_windows[:32],
        dtype=torch.float32,
    )

    print("\nInput shape:", tuple(x_normal.shape))

    # 2. Configure EAS.
    eas_cfg = EASConfig(
        window=16,
        epsilon=10,
        phi=1.0,
        d_dims=5,
        noise_std=0.1,
    )

    eas = EnhancedAnomalySimulation(eas_cfg, seed=42)

    # Generate synthetic abnormal samples.
    x_abnormal, masks, metadata = eas.generate_batch(
        x_normal,
        donor_pool=torch.tensor(
            dataset.train_windows,
            dtype=torch.float32,
        ),
    )

    print("EAS abnormal shape:", tuple(x_abnormal.shape))
    print("EAS masks shape:", tuple(masks.shape))
    print("Generated samples:", len(metadata))

    # 3. Configure STFE.
    stfe_cfg = STFEConfig(
        n_vars=1,
        window=16,
        d_model=64,
        heads=4,
        layers=1,
        dropout=0.1,
    )

    stfe = STFE(stfe_cfg)

    z_normal = stfe(x_normal)
    z_abnormal = stfe(x_abnormal)

    print("\nNormal STFE output:", tuple(z_normal.shape))
    print("Abnormal STFE output:", tuple(z_abnormal.shape))

    # 4. Configure TrKB.
    trkb_cfg = TrKBConfig(
        slots=300,
        c_dim=128,
        tau=0.5,
        lambdas=(0.5, 1.0, 0.5, 1.0),
        lambda_balance=0.5,
        lambda_align=1.0,
    )

    trkb = TripletKnowledgeBase(trkb_cfg)

    # 5. Calculate the training loss.
    loss, loss_dict = trkb.compute_total_loss(
        z_normal,
        z_abnormal,
    )

    print("\nTotal loss:", float(loss.detach()))
    print("Loss components:")

    for name, value in loss_dict.items():
        print(f"  {name}: {value:.6f}")

    # 6. Verify anomaly scoring.
    scores = trkb.anomaly_score(z_normal)

    print("\nAnomaly score shape:", tuple(scores.shape))

    # 7. Final checks.
    assert z_normal.shape == (32, 16, 128)
    assert z_abnormal.shape == (32, 16, 128)
    assert scores.shape == (32, 16)
    assert torch.isfinite(loss)
    assert torch.isfinite(scores).all()

    print("\n" + "=" * 60)
    print("FORWARD-PASS TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
