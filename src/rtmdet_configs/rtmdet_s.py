# Point de départ : configuration de base de RTMDet
_base_ = '../../mmdetection/configs/rtmdet/rtmdet_s_8xb32-300e_coco.py'

# Chemin du checkpoint pré-entraîné
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20221025_161517-5b432ee0.pth'

# Backend pour la gestion de fichiers distants (laisser à None si inutilisé)
backend_args = None

# Chemin vers les données locales
data_root = 'datasets/dataset_gt'

# Nombre de classes dans ton dataset
num_classes = 1

# Modèle : modification du nombre de classes
model = dict(
    bbox_head=dict(num_classes=num_classes)
)

# Dataloader pour l'entraînement
train_dataloader = dict(
    batch_size=16,
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='labels/coco/train.json',
        data_prefix=dict(img='images/train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
    )
)

# Dataloader pour la validation
val_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='labels/coco/val.json',
        data_prefix=dict(img='images/val/')
    )
)

# Test identique à validation
test_dataloader = val_dataloader

# Évaluateur COCO pour la validation
val_evaluator = dict(
    type='CocoMetric',
    ann_file=f'{data_root}/labels/coco/val.json',
    metric='bbox'
)

# Évaluateur pour le test = même que validation
test_evaluator = val_evaluator

# Configuration du processus d'entraînement
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=300,
    val_interval=10
)

# Optimiseur
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.004, weight_decay=0.05),
    paramwise_cfg=dict(
        norm_decay_mult=0,
        bias_decay_mult=0,
        bypass_duplicate=True
    )
)

# Scheduler de LR
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-5,
        by_epoch=False,
        begin=0,
        end=1000
    ),
    dict(
        type='CosineAnnealingLR',
        T_max=150,
        eta_min=0.0002,
        begin=150,
        end=300,
        by_epoch=True,
        convert_to_iter_based=True
    )
]

# Hooks personnalisés
custom_hooks = [
    # Hook pour changer de pipeline à l'époque 280
    dict(
        type='PipelineSwitchHook',
        switch_epoch=280,
        switch_pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='RandomResize', scale=(640, 640), ratio_range=(0.5, 2.0), keep_ratio=True),
            dict(type='RandomCrop', crop_size=(640, 640)),
            dict(type='YOLOXHSVRandomAug'),
            dict(type='RandomFlip', prob=0.5),
            dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
            dict(type='PackDetInputs'),
        ]
    ),
    # EMA Hook
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49
    )
]
