"""Central defaults and the ablation variants (one change per step)."""

DEFAULTS = dict(
    backbone="efficientnet_b0",   
    img_size=224,
    epochs=30,
    patience=5,                   # early stopping on validation AUC
    batch_size=32,                
    accum_steps=1,
    lr=2e-4,                      # backbone learning rate
    head_lr_mult=5.0,             # new layers (fusion / classifier) learn faster
    weight_decay=1e-2,
    dropout=0.3,
    num_workers=2,
    amp=True,
    processed_dir="data/processed",
    out_dir="results/ablation",
    smoke=False,
    overwrite=False,
)

# Each variant adds exactly one component to the previous one.
VARIANTS = {
    "A_baseline":    dict(cbam=False, fusion=False, loss="ce",    aug="basic"),
    "B_cbam":        dict(cbam=True,  fusion=False, loss="ce",    aug="basic"),
    "C_cbam_fusion": dict(cbam=True,  fusion=True,  loss="ce",    aug="basic"),
    "D_plus_focal":  dict(cbam=True,  fusion=True,  loss="focal", aug="basic"),
    "E_full":        dict(cbam=True,  fusion=True,  loss="focal", aug="strong"),
}