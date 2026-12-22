# Extra check (fork only): every model name listed in docs/getting_started/intro_tutorials/02_model_loader.md, loaded the way that page says

```python
from deepforest import main
for name in ["weecology/deepforest-tree", "weecology/deepforest-bird", "weecology/deepforest-livestock",
             "weecology/everglades-nest-detection", "weecology/cropmodel-deadtrees"]:
    try:
        m = main.deepforest()
        m.load_model(model_name=name, revision="main")
        print("LOADED", name, type(m.model).__name__, getattr(m, "label_dict", None))
    except Exception as e:
        print("FAILED", name, type(e).__name__, str(e)[:300])
```
