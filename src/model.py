"""
Multimodal CCTV accident prediction with PyTorch Lightning.
"""

import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import resnet18, ResNet18_Weights
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torchmetrics.classification import BinaryAveragePrecision
from pathlib import Path
from lightning.pytorch.loggers import TensorBoardLogger

#1. Setting in config.py
from config import (TRAIN_PATH, VAL_PATH, BATCH_SIZE, NUM_WORKERS, MAX_EPOCHS, LEARNING_RATE,
                    SEED, USE_DETECTOR, FREEZE_SCENE, MODEL_DIR, NEGATIVE_SAMPLE, POS_WEIGHT, IMAGE_SIZE)
from traffic_data_prep import TrafficDataset

# 2. Dataset and DataLoaders
def make_loaders():
    train_ds = TrafficDataset.load(TRAIN_PATH, augment=True)
    val_ds = TrafficDataset.load(VAL_PATH)

    labels = train_ds.targets.long()

    # Sampling probabilities: 90% negative, 10% positive
    class_weights = torch.tensor([NEGATIVE_SAMPLE, 1-NEGATIVE_SAMPLE])
    class_counts = torch.bincount(labels, minlength=2)

    sample_weights = class_weights[labels] / class_counts[labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )

    return train_loader, val_loader, train_ds.features.shape[1]

# 3. Scene Embedding (swap any encoder returning [B,D])
class ResNetSceneEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity() # FC to feature extractor
        self.backbone = net
        self.output_dim = 512
    def forward(self, x):
        # Images are already ImageNet-normalized by TrafficDataset.
        return self.backbone(x)


class DINOv2SceneEncoder(nn.Module):
    def __init__(self, checkpoint='facebook/dinov2-small'):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(checkpoint)                     
        self.output_dim = self.backbone.config.hidden_size
    def forward(self, x):
        return self.backbone(pixel_values=x).last_hidden_state[:, 0]  # CLS token


# 4. Object Detection (frozen RT-DETR, per-image vehicle statistics)
class RTDETRVehicleFeatures(nn.Module):
    """Produces [car, motorcycle, bus, truck] counts + mean confidence."""
    def __init__(self, checkpoint='PekingU/rtdetr_r50vd', threshold=0.4):
        super().__init__()
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
        self.detector = RTDetrForObjectDetection.from_pretrained(checkpoint)
        self.processor = RTDetrImageProcessor.from_pretrained(checkpoint)
        self.threshold = threshold 
        self.output_dim = 5
        self.detector.requires_grad_(False)
        self.detector.eval()
        # COCO category IDs from this checkpoint's own class mapping.
        names = ('car', 'motorbike', 'bus', 'truck')
        mapping = {str(label).lower(): int(i)
                   for i, label in self.detector.config.id2label.items()}
        self.vehicle_ids = [mapping[name] for name in names]
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(False)  # Keep detector frozen and in evaluation mode.
        return self

    @torch.no_grad()
    def forward(self, images):
        # TrafficDataset normalizes images. Undo that before RT-DETR's own processor.
        rgb = (images.float() * self.std + self.mean).clamp(0, 1)
        inputs = self.processor(
            images=list(rgb.detach().cpu()), return_tensors='pt', do_rescale=False
        )
        inputs = {key: value.to(images.device) for key, value in inputs.items()}
        outputs = self.detector(**inputs)
        sizes = torch.tensor([[rgb.shape[-2], rgb.shape[-1]]], device=images.device)
        sizes = sizes.expand(images.shape[0], -1)
        detections = self.processor.post_process_object_detection(
            outputs, threshold=self.threshold, target_sizes=sizes
        )
        rows = []
        for result in detections:
            labels, scores = result['labels'], result['scores']
            counts = torch.stack([(labels == idx).sum() for idx in self.vehicle_ids]).float()
            vehicle_mask = torch.isin(labels, torch.tensor(self.vehicle_ids, device=labels.device))
            vehicle_scores = scores[vehicle_mask]
            mean_conf = vehicle_scores.sum() / vehicle_scores.numel() if vehicle_scores.numel() else scores.new_zeros(())
            rows.append(torch.cat([counts, mean_conf.unsqueeze(0)]))
        return torch.stack(rows)


# 5. Multimodal Fusion Model
class AccidentNetwork(nn.Module):
    def __init__(self, scene_model, num_tabular, detector=None):
        super().__init__()
        self.scene_model = scene_model
        if FREEZE_SCENE:
            self.scene_model.requires_grad_(False)
        self.detector = detector
        self.scene_projection = nn.Sequential(
            nn.Linear(scene_model.output_dim, 128), nn.ReLU())
        self.tabular_encoder = nn.Sequential(
            nn.Linear(num_tabular, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU())
        detection_dim = detector.output_dim if detector is not None else 0
        self.classifier = nn.Sequential(
            nn.Linear(128 + 32 + detection_dim, 64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, images, tabular):
        if FREEZE_SCENE:
            self.scene_model.eval()
            with torch.no_grad():
                scene_features = self.scene_model(images)
        else:
            scene_features = self.scene_model(images)
        features = [self.scene_projection(scene_features),
                    self.tabular_encoder(tabular.float())]
        if self.detector is not None:
            features.append(self.detector(images).to(features[0].dtype))
        return self.classifier(torch.cat(features, dim=1)).squeeze(1)


# 6. PyTorch Lightning Training
class AccidentLightning(L.LightningModule):
    def __init__(self, model, lr=LEARNING_RATE, pos_weight=1.0):
        super().__init__()
        self.model = model
        self.save_hyperparameters({
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "max_epochs": MAX_EPOCHS,
            "learning_rate": lr,
            "seed": SEED,
            "image_size": IMAGE_SIZE,
            "negative_sample": NEGATIVE_SAMPLE,
            "pos_weight": pos_weight,
            "use_detector": USE_DETECTOR,
            "freeze_scene": FREEZE_SCENE,
        })
        self.lr = lr
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
        self.val_ap = BinaryAveragePrecision()

    def forward(self, images, tabular):
        return self.model(images, tabular)

    def step(self, batch, stage):
        images = batch['image']
        tabular = batch['features']
        labels = batch['target']
        labels = labels.float().view(-1)
        logits = self(images.float(), tabular.float())
        loss = self.loss_fn(logits, labels)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        accuracy = (preds == labels).float().mean()
        if stage == "val":
            self.val_ap.update(torch.sigmoid(logits), labels.long())
            self.log("val_ap", self.val_ap, on_step=False, on_epoch=True,
                     prog_bar=True, batch_size=len(labels))
        self.log(f'{stage}_loss', loss, on_step=False, on_epoch=True,
                 prog_bar=True, batch_size=len(labels))
        self.log(f'{stage}_accuracy', accuracy, on_step=False, on_epoch=True,
                 batch_size=len(labels))
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        self.step(batch, 'val')

    def configure_optimizers(self):
        return torch.optim.AdamW(
            (p for p in self.parameters() if p.requires_grad), lr=self.lr)

# Checkpoint helper function
def next_run_dir():
    checkpoint_root = MODEL_DIR / 'checkpoint'  
    run_number = 1

    while (checkpoint_root / f'run_{run_number}').exists():
        run_number += 1

    run_dir = checkpoint_root / f'run_{run_number}'
    run_dir.mkdir(parents=True)

    return run_dir

# 7. Checkpoints, Early Stopping and Run
def train_model():
    try:
        L.seed_everything(SEED, workers=True)
        train_loader, val_loader, num_tabular = make_loaders()

        # Change only this line to swap scene backbones.
        model = DINOv2SceneEncoder()  # or ResNetSceneEncoder()

        detector = RTDETRVehicleFeatures() if USE_DETECTOR else None
        network = AccidentNetwork(model, num_tabular=num_tabular, detector=detector)

        # Compute a positive-class weight from the training labels.
        # Labels are already held in memory; no need to read every image.
        targets = train_loader.dataset.targets
        positives = targets.sum().item()
        total = targets.numel()
        if positives == 0:
            raise ValueError('Training dataset contains no positive accident labels.')
        #pos_weight = (total - positives) / positives
        pos_weight = POS_WEIGHT
        print(f'Train positives: {int(positives)}/{total}; pos_weight={pos_weight:.2f}')

        lightning_model = AccidentLightning(network, pos_weight=pos_weight)
        
        # Callbacks
        run_dir = next_run_dir()
        print('Checkpoint directory:', run_dir)

        checkpoint = ModelCheckpoint(
            dirpath=run_dir,
            filename='accident-{epoch:02d}-{val_loss:.4f}',
            monitor='val_ap',
            mode='max',
            save_top_k=1,
            save_last=True
        )
        early_stop = EarlyStopping(monitor='val_ap', mode='max', patience=4)

        logger = TensorBoardLogger(save_dir= str(run_dir),
                                   name='',
                                   version='')

        # Train
        trainer = L.Trainer(
            max_epochs=MAX_EPOCHS,
            accelerator='auto', devices=1,
            callbacks=[checkpoint, early_stop],
            logger=logger,
            default_root_dir=str(run_dir),
            gradient_clip_val=1.0,
            log_every_n_steps=10,
            num_sanity_val_steps=0,
        )
        trainer.fit(lightning_model, train_loader, val_loader)
        print('Best checkpoint:', checkpoint.best_model_path)

    except Exception as exc:
        print(f'Model training failed: {type(exc).__name__}: {exc}')
        raise

def main():
    train_model()


if __name__ == '__main__':
    main()