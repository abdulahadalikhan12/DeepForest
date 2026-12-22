# Extra check (fork only): CLI claims in docs/user_guide/16_prediction.md L17, L36 and L53

```python
import subprocess
for cmd in (["deepforest", "--show-config"], ["deepforest", "config"], ["deepforest", "predict", "--help"]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("$", " ".join(cmd), "-> exit", r.returncode)
    print((r.stdout + r.stderr)[-1500:])
```
