Checks behind the edited CropModel guide.

```python
import os
import pandas as pd, torch
from deepforest import get_data, main
from deepforest.model import CropModel
from torchvision.models import resnet101

df = pd.read_csv(get_data("testfile_multi.csv"))
CropModel().write_crops(
    root_dir=os.path.dirname(get_data("SOAP_061.png")),
    images=df["image_path"].tolist(),
    boxes=df[["xmin", "ymin", "xmax", "ymax"]].values.tolist(),
    labels=df["label"].tolist(),
    savedir="crops",
)
print({d: len(os.listdir(f"crops/{d}")) for d in os.listdir("crops")})
```

Guide "Model Architecture and Training" block, on CPU with real paths:

```python
crop_model = CropModel()
crop_model.create_trainer(max_epochs=1, accelerator="cpu", devices=1, limit_train_batches=1, limit_val_batches=1)
crop_model.load_from_disk(train_dir="crops", val_dir="crops")
crop_model.trainer.fit(crop_model)
crop_model.trainer.validate(crop_model)
assert crop_model.model.fc.out_features == 2
assert crop_model.numeric_to_label_dict == {0: "Alive", 1: "Dead"}
```

Custom backbone: train from disk, save, reload, predict.

```python
class ResNet101CropModel(CropModel):
    def create_model(self, num_classes, architecture=None):
        super().create_model(num_classes, architecture)
        self.model = resnet101(weights="DEFAULT")
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, num_classes)

custom = ResNet101CropModel()
custom.create_trainer(max_epochs=1, accelerator="cpu", devices=1, limit_train_batches=1, limit_val_batches=1)
custom.load_from_disk(train_dir="crops", val_dir="crops")
custom.trainer.fit(custom)
custom.trainer.save_checkpoint("custom.ckpt")
loaded = ResNet101CropModel.load_from_checkpoint("custom.ckpt")
assert loaded.label_dict == custom.label_dict
assert len(loaded.model.layer3) == 23, "not a resnet101"
assert all(torch.equal(a, b) for a, b in zip(custom.parameters(), loaded.parameters()))
m = main.deepforest(); m.create_trainer()
res = m.predict_tile(path=get_data("SOAP_061.png"), crop_model=loaded)
print(res[["cropmodel_label", "cropmodel_score"]].head())
assert set(res.cropmodel_label) <= {"Alive", "Dead"}
```

predict_tile ignores get_transform and uses the config:

```python
from unittest import mock
from deepforest.datasets import cropmodel as ds
seen = []
orig = ds.bounding_box_transform
def spy(**kw):
    seen.append(kw); return orig(**kw)
cfg = CropModel(config_args={"resize": [300, 300], "normalize": {"mean": [0.5]*3, "std": [0.5]*3}})
cfg.create_model(num_classes=2)
cfg.label_dict = {"Alive": 0, "Dead": 1}; cfg.numeric_to_label_dict = {0: "Alive", 1: "Dead"}
def boom(augmentations):
    raise AssertionError("get_transform was called")
cfg.get_transform = boom
with mock.patch.object(ds, "bounding_box_transform", spy):
    m.predict_tile(path=get_data("SOAP_061.png"), crop_model=cfg)
print(seen)
assert list(seen[0]["resize"]) == [300, 300] and seen[0]["normalize"].mean == [0.5]*3
```

Outputs for the guide:

```python
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
crop = CropModel(); crop.create_model(num_classes=2)
crop.label_dict = {"Alive": 0, "Dead": 1}; crop.numeric_to_label_dict = {0: "Alive", 1: "Dead"}
sp = CropModel(); sp.create_model(num_classes=3)
sp.label_dict = {"Fir": 0, "Oak": 1, "Pine": 2}; sp.numeric_to_label_dict = {0: "Fir", 1: "Oak", 2: "Pine"}
r1 = m.predict_tile(path=get_data("SOAP_061.png"), crop_model=crop)
print(list(r1.columns)); print(r1.drop(columns="geometry").head())
r2 = m.predict_tile(path=get_data("SOAP_061.png"), crop_model=[crop, sp])
print(list(r2.columns)); print(r2.drop(columns="geometry").head())
print(r1[["label", "score", "cropmodel_label", "cropmodel_score"]].head())
print(r2.filter(like="cropmodel").head())
```

Passing model= does not survive a checkpoint reload:

```python
import copy
passed = CropModel(model=resnet101(weights=None, num_classes=2))
passed.label_dict = {"Alive": 0, "Dead": 1}
passed.create_trainer(accelerator="cpu", devices=1)
passed.trainer.strategy.connect(passed)
passed.trainer.save_checkpoint("passed.ckpt")
try:
    CropModel.load_from_checkpoint("passed.ckpt")
    print("RESULT: loaded fine")
except Exception as e:
    print("RESULT:", type(e).__name__, str(e)[:300])
```

Guide "Making Predictions on a Dataset" block, CPU and real folders:

```python
from pytorch_lightning import Trainer
from torchvision.datasets import ImageFolder
cropmodel = ResNet101CropModel.load_from_checkpoint("custom.ckpt")
val_ds = ImageFolder(root="crops", transform=cropmodel.get_transform(augmentations=None))
crop_dataloader = cropmodel.predict_dataloader(val_ds)
trainer = Trainer(accelerator="cpu", devices=1, max_epochs=1, logger=False, enable_checkpointing=False)
crop_results = trainer.predict(cropmodel, crop_dataloader)
label, score = cropmodel.postprocess_predictions(crop_results)
label_names = [cropmodel.numeric_to_label_dict[x] for x in label]
print(len(label_names), set(label_names))
assert len(label_names) == len(val_ds)
```

balance_classes turns the weighted sampler on:

```python
b = CropModel(config_args={"balance_classes": True})
b.load_from_disk(train_dir="crops", val_dir="crops")
print(type(b.train_dataloader().sampler).__name__)
assert type(b.train_dataloader().sampler).__name__ == "WeightedRandomSampler"
```
