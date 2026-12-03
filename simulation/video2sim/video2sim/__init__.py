"""video2sim — phone video to photoreal Isaac Sim scene with physics collider.

Pipeline stages (each module is importable AND runnable as ``python -m video2sim.<module>``):
  extract -> sfm -> train (gsplat) -> nurec export -> isaac scene / collider.

Interpreter contract (do NOT auto-switch — run each stage under its own venv):
  - main venv:      /path/to/geometry-env/bin/python  (torch/gsplat/pycolmap/open3d/scipy)
  - NuRec export:   /path/to/nurec-env/bin/python
  - Isaac scene:    /path/to/isaac-env/bin/python
  - LingBot infer:  main venv + PYTHONPATH=<lingbot fork> + ninja on PATH
"""
